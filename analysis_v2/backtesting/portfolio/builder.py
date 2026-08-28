"""PortfolioBuilder — ConstraintSet-driven QP portfolio solver (T4).

T2 migrated a fixed 5-constraint optimizer (``w>=0``, ``sum=1``, individual
cap, turnover, tradable freeze) out of ``ml/`` so the main chain could reach
it. This module replaces that fixed constraint set with a full translation
of ``ConstraintSet`` (T3) into cvxpy — every field in
``docs/design/alpha_backend_detailed_design_20260820.md`` §4.1 is now
solvable — and replaces the dense ``quad_form(w, Sigma)`` risk term with the
factor-structure expansion (``translate.factor_risk_expr``) that makes
n~4000 tractable (§4.3).

Failure handling follows T1's established contract: no silent degradation.
``SolverUnavailable`` if cvxpy/the requested backend isn't installed,
``InfeasibleConstraints`` (with a ``ConstraintDiagnostics`` payload) if the
constraint set has no feasible point, ``SolverFailed`` for any other
non-optimal terminal status. An ``optimal_inaccurate`` result is returned
(not raised) with ``BuildResult.status`` marked accordingly — the caller
decides whether that precision is good enough.

Layering note (CLAUDE.md rule 1: ``backtesting/`` must not import
``analysis_v2.strategies``): the task doc's two-stage ``min_holdings``
handling (§3.4) calls for a post-hoc ``strategies/risk/min_holdings.py::
enforce_min_holdings`` pass. That import is not available from this module
— ``PortfolioBuilder`` can only apply the *first* stage (the
``abs_stock_floor`` bound at solve time) and report the realized holdings
count in ``BuildResult.diagnostics``; the second stage is the
**caller's** responsibility (a strategies-layer wrapper calls ``build()``
then ``enforce_min_holdings`` — see ``tests/backtesting/
test_portfolio_product_lines.py`` for the composition). ``max_holdings`` has
no such existing helper, and — like ``min_holdings`` — has no convex
solve-time formulation (that would be a cardinality/integer constraint, an
explicit non-goal), so this module applies it itself as a deterministic
post-solve step (keep the top ``max_holdings`` positions by weight,
renormalize): that stays inside this module because it is pure numpy, not a
``strategies`` import.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.portfolio.backends import resolve_backend
from analysis_v2.backtesting.portfolio.constraints import (
    ConstraintSet,
    validate_constraint_set,
)
from analysis_v2.backtesting.portfolio.diagnostics import (
    ConstraintDiagnostics,
    ConstraintReport,
    diagnose_infeasibility,
)
from analysis_v2.backtesting.portfolio.translate import (
    ProblemData,
    _align_cap,
    build_constraint_groups,
    build_objective,
    build_problem_data,
    requires_conic_solver,
)
from analysis_v2.core.exceptions import InfeasibleConstraints, SolverFailed

if TYPE_CHECKING:
    from analysis_v2.factors.risk_model.model import RiskModel

_INFEASIBLE_STATUSES = {"infeasible", "infeasible_inaccurate"}
_INACCURATE_STATUSES = {"optimal_inaccurate"}
_MAX_RELAX_ATTEMPTS = 3


@dataclass(frozen=True)
class BuildResult:
    """Result of a ``PortfolioBuilder.build()`` call."""

    weights: pd.Series
    status: str  # "optimal" / "optimal_inaccurate"
    diagnostics: ConstraintDiagnostics
    objective_value: float


# OSQP (ADMM) is the T2 legacy default and is what the regression-parity
# test (tests/backtesting/test_portfolio_builder.py) is calibrated against
# — those cases are small (n in [20, 40], the "5-constraint subset"). Past
# that size OSQP's iteration count grows fast with the
# number of box/linear constraints T4 adds (style/industry/active-deviation
# bounds): empirically CLARABEL (interior-point, conic-capable) solves the
# same n=4000/k=41 problem in ~0.8s vs. OSQP's ~8s and OSQP degrading to
# "optimal_inaccurate"/"user_limit" beyond n~2000 at default tolerances (see
# task doc §7 "评估换求解器"). _LEGACY_SOLVER_MAX_N draws the line at the
# regression test's own size range so its exact-match guarantee is
# untouched.
_LEGACY_SOLVER_MAX_N = 100


def _select_solver_kwargs(cs: ConstraintSet, n: int, cp: Any) -> dict[str, Any]:
    if requires_conic_solver(cs) or n > _LEGACY_SOLVER_MAX_N:
        # A genuine quadratic *constraint* (TE budget, sharpe/alpha_max risk
        # budget) needs an SOC-capable solver — OSQP is QP-only.
        return {"solver": cp.CLARABEL}
    return {"solver": cp.OSQP, "warm_start": True}


class PortfolioBuilder:
    """ConstraintSet-driven quadratic/conic portfolio optimizer.

    Requires cvxpy/osqp (required dependencies, see pyproject.toml). Raises
    ``SolverUnavailable`` / ``SolverFailed`` / ``InfeasibleConstraints``
    rather than silently degrading to an equal-weight portfolio.
    """

    def __init__(self, constraints: ConstraintSet, backend: str = "cvxpy") -> None:
        self.constraints = validate_constraint_set(constraints)
        self.backend = backend

    def build(
        self,
        alpha: pd.Series,
        risk_model: RiskModel,
        *,
        benchmark_weights: pd.Series | None = None,
        prev_weights: pd.Series | None = None,
        tradable: pd.Series | None = None,
        industry: pd.Series | None = None,
        buckets: pd.Series | None = None,
        mcap: pd.Series | None = None,
    ) -> BuildResult:
        """Solve one cross-section. Callers assemble the resulting per-date
        weight vectors into a date x symbol matrix themselves (§4.2).

        Raises
        ------
        SolverUnavailable
            The configured backend (cvxpy) is not installed.
        InfeasibleConstraints
            No feasible point exists; ``.diagnostics`` names the conflicting
            constraint groups (leave-one-out search, see ``diagnostics.py``).
        SolverFailed
            The solver ran but returned a non-optimal, non-infeasible status.
        """
        cp = resolve_backend(self.backend)
        cs = self.constraints
        data = build_problem_data(
            cs,
            alpha,
            risk_model,
            benchmark_weights,
            prev_weights,
            tradable,
            industry,
            buckets,
            mcap,
        )

        w = cp.Variable(data.n)
        a = w - data.w_bench

        status, w_value, obj_value, relaxed, final_groups = self._solve_with_relaxation(
            cs, data, w, a, cp
        )

        if status in _INFEASIBLE_STATUSES:
            diag = diagnose_infeasibility(
                final_groups, w, cp, _select_solver_kwargs(cs, data.n, cp)
            )
            message = (
                f"QP/conic solve infeasible (status={status!r}, "
                f"n_stocks={data.n}); see diagnostics.conflicts for the "
                "constraint groups whose removal restores feasibility."
            )
            raise InfeasibleConstraints(message, diagnostics=diag)

        if w_value is None or status not in ({"optimal"} | _INACCURATE_STATUSES):
            message = (
                f"solve returned no usable solution (status={status!r}, "
                f"n_stocks={data.n})"
            )
            raise SolverFailed(message)

        weights = pd.Series(w_value, index=data.stocks)
        weights = _clean_solver_dust(weights)
        weights = _apply_max_holdings(cs, weights)

        diagnostics = _build_success_diagnostics(cs, data, weights, status, relaxed)
        return BuildResult(
            weights=weights,
            status=status,
            diagnostics=diagnostics,
            objective_value=float(obj_value) if obj_value is not None else float("nan"),
        )

    def _solve_with_relaxation(
        self,
        cs: ConstraintSet,
        data: ProblemData,
        w: Any,
        a: Any,
        cp: Any,
    ) -> tuple[str, Any, float | None, tuple[str, ...], list[tuple[str, list[Any]]]]:
        """Solve, and on infeasibility relax in the fixed order the task
        spec mandates: te_target first, then turnover_limit. Style and
        industry constraints are never auto-relaxed (§3.5)."""
        relaxed_log: list[str] = []
        working_cs = cs
        solver_kwargs = _select_solver_kwargs(cs, data.n, cp)

        groups = build_constraint_groups(working_cs, data, w, a, cp)
        objective, extra_groups = build_objective(working_cs, data, w, a, cp)
        groups = groups + extra_groups

        for _attempt in range(_MAX_RELAX_ATTEMPTS):
            cons = [c for _, group in groups for c in group]
            prob = cp.Problem(objective, cons)
            prob.solve(**solver_kwargs)
            status = str(prob.status)
            if status not in _INFEASIBLE_STATUSES:
                return status, w.value, prob.value, tuple(relaxed_log), groups

            if working_cs.te_target is not None and not any(
                "te_target" in r for r in relaxed_log
            ):
                new_te = working_cs.te_target * 1.5
                relaxed_log.append(
                    f"te_target {working_cs.te_target:.6g} -> {new_te:.6g}"
                )
                working_cs = dataclasses.replace(working_cs, te_target=new_te)
            elif working_cs.turnover_limit is not None and not any(
                "turnover_limit" in r for r in relaxed_log
            ):
                new_to = min(1.0, working_cs.turnover_limit * 1.5)
                relaxed_log.append(
                    f"turnover_limit {working_cs.turnover_limit:.6g} -> {new_to:.6g}"
                )
                working_cs = dataclasses.replace(working_cs, turnover_limit=new_to)
            else:
                break

            groups = build_constraint_groups(working_cs, data, w, a, cp)
            objective, extra_groups = build_objective(working_cs, data, w, a, cp)
            groups = groups + extra_groups

        return status, w.value, prob.value, tuple(relaxed_log), groups


_DUST_EPS = 1e-9


def _clean_solver_dust(weights: pd.Series) -> pd.Series:
    """Zero out sub-``_DUST_EPS`` numerical noise the solver leaves on
    nominally-unconstrained names (observed: ~1e-11 to 1e-10 magnitude,
    both signs, on names no bound pushes to exactly 0).

    Without this, a caller composing the two-stage ``min_holdings`` fallback
    (module docstring) gets a false negative: ``strategies/risk/
    min_holdings.py::enforce_min_holdings`` treats anything with
    ``abs() > 1e-12`` as "held", so thousands of dust values around 1e-11
    already clear that bar and the dilute step silently no-ops even though
    the portfolio's *real* (economically meaningful) holdings count is far
    below the target.
    """
    return weights.where(weights.abs() >= _DUST_EPS, 0.0)


def _apply_max_holdings(cs: ConstraintSet, weights: pd.Series) -> pd.Series:
    """Post-solve top-K truncation — see module docstring's layering note
    for why this can't be a solve-time cardinality constraint."""
    if cs.max_holdings is None:
        return weights
    held = weights[weights.abs() > 1e-8]
    if len(held) <= cs.max_holdings:
        return weights
    keep = held.abs().sort_values(ascending=False).index[: cs.max_holdings]
    out = weights.copy()
    out.loc[~out.index.isin(keep)] = 0.0
    total = out.sum()
    if total > 1e-8:
        out = out / total
    return out


def _build_success_diagnostics(
    cs: ConstraintSet,
    data: ProblemData,
    weights: pd.Series,
    status: str,
    relaxed: tuple[str, ...],
) -> ConstraintDiagnostics:
    """Realized value vs. configured bound for every active constraint —
    the compliance evidence T10 consumes, not just debugging output."""
    w = weights.to_numpy()
    a = w - data.w_bench
    reports: list[ConstraintReport] = []

    budget_gap = abs(float(w.sum()) - 1.0)
    reports.append(
        ConstraintReport(
            name="budget",
            detail=f"sum(w)={w.sum():.8f} (target 1.0, gap={budget_gap:.2e})",
            satisfied=budget_gap < 1e-4,
        )
    )

    if cs.active_stock_dev is not None:
        worst = float(np.max(np.abs(a))) if data.n else 0.0
        reports.append(
            ConstraintReport(
                name="active_stock_dev",
                detail=f"max|a|={worst:.6f} (limit {cs.active_stock_dev})",
                satisfied=worst <= cs.active_stock_dev + 1e-6,
            )
        )

    if cs.abs_stock_cap is not None:
        cap = _align_cap(cs.abs_stock_cap, data.stocks)
        over = float(np.max(w - cap)) if data.n else 0.0
        reports.append(
            ConstraintReport(
                name="abs_stock_cap",
                detail=f"max(w-cap)={over:.6f}",
                satisfied=over <= 1e-6,
            )
        )

    if cs.constituent_min is not None:
        m = (data.w_bench > 0).astype(float)
        coverage = float(m @ w)
        reports.append(
            ConstraintReport(
                name="constituent_min",
                detail=f"coverage={coverage:.4f} (target >= {cs.constituent_min})",
                satisfied=coverage >= cs.constituent_min - 1e-6,
            )
        )

    if cs.turnover_limit is not None:
        turnover = float(np.abs(w - data.w_prev).sum() / 2.0)
        reports.append(
            ConstraintReport(
                name="turnover_limit",
                detail=f"turnover={turnover:.4f} (limit {cs.turnover_limit})",
                satisfied=turnover <= cs.turnover_limit + 1e-6,
            )
        )

    if cs.min_holdings is not None or cs.max_holdings is not None:
        held = int((np.abs(w) > 1e-8).sum())
        lo = cs.min_holdings if cs.min_holdings is not None else "-"
        hi = cs.max_holdings if cs.max_holdings is not None else "-"
        min_ok = cs.min_holdings is None or held >= cs.min_holdings
        max_ok = cs.max_holdings is None or held <= cs.max_holdings
        reports.append(
            ConstraintReport(
                name="holdings_count",
                detail=(
                    f"held={held} (target [{lo}, {hi}])"
                    + (
                        ""
                        if min_ok
                        else " — below min_holdings; caller must "
                        "run enforce_min_holdings post-hoc, see module docstring"
                    )
                ),
                satisfied=min_ok and max_ok,
            )
        )

    return ConstraintDiagnostics(status=status, reports=tuple(reports), relaxed=relaxed)


__all__ = ["BuildResult", "PortfolioBuilder"]
