"""ConstraintSet -> cvxpy translation layer (T4).

This module owns the "how": every ``ConstraintSet`` field becomes a named
group of cvxpy constraints, and the risk model's factor structure
(``Sigma = B Sigma_f B.T + Delta``) becomes an O(n*k) risk expression instead
of an O(n^2) dense ``quad_form``. ``builder.py`` orchestrates solving and
failure handling; this module has no solve loop of its own — every function
here is a pure "build an expression/constraint list" step, so each can be
unit-tested against a known optimum without touching a solver's retry logic.

Active-weight convention (design doc §4.4): ``a = w - w_bench`` for every
relative constraint (active deviation, style, industry, bucket fit, TE).
When no benchmark weights are supplied, ``w_bench`` is the zero vector, so
``a == w`` and the same constraint code doubles as an absolute-weight bound
— no special-casing needed for ``benchmark=None`` product lines.

Factor-group naming convention: ``RiskModel.exposures`` mixes style, industry
dummy, and country columns into one ``B`` (T6, ``factors/risk_model/
exposures.py``). Industry dummies are always named ``ind_<code>``
(``industry_dummy_panels``, ``prefix="ind"``) and the country factor is
always named ``"country"`` (``assemble_exposure_panels``'s default
``country_factor_name``). Style factors are everything else. This module
relies on that convention rather than re-deriving it, since it is fixed by
the production pipeline (T6) and not carried anywhere else on ``RiskModel``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.backtesting.portfolio.constraints import ConstraintSet
    from analysis_v2.factors.risk_model.model import RiskModel

INDUSTRY_PREFIX = "ind_"
COUNTRY_FACTOR_NAME = "country"


def split_factor_groups(columns: list[str]) -> tuple[list[str], list[str]]:
    """Split ``RiskModel.exposures`` column names into (style, non_style).

    Non-string column labels (e.g. a degenerate identity-exposure model
    whose "factor names" are raw symbol identifiers — see
    ``ml/platform/components/portfolio/qp_optimizer.py::
    _identity_risk_model``) can never match the industry/country naming
    convention and are always treated as style.
    """
    style = [
        c
        for c in columns
        if not (
            isinstance(c, str)
            and (c.startswith(INDUSTRY_PREFIX) or c == COUNTRY_FACTOR_NAME)
        )
    ]
    non_style = [c for c in columns if c not in style]
    return style, non_style


def requires_conic_solver(cs: ConstraintSet) -> bool:
    """``True`` iff the translated problem has a genuine quadratic
    *constraint* (TE budget, or the sharpe/alpha_max risk-budget
    reformulation) rather than only a quadratic *objective* term.

    OSQP is a QP-only solver: quadratic terms are fine in the objective but
    not as a constraint (that needs an SOC/conic reformulation). cvxpy can
    do that reformulation automatically for a conic solver (CLARABEL here)
    but not for OSQP.
    """
    return cs.te_target is not None or cs.objective in ("alpha_max", "sharpe")


@dataclass(frozen=True)
class ProblemData:
    """Every input array a build() call needs, aligned to one ``stocks``
    index (``alpha.index``) and validated for the fields ``constraints``
    actually uses."""

    stocks: pd.Index
    n: int
    alpha: np.ndarray
    B: np.ndarray  # (n, k) — full exposures (style + industry + country)
    factor_names: list[str]
    style_cols: list[str]
    Sigma_f: np.ndarray  # (k, k)
    sqrt_delta: np.ndarray  # (n,) — specific_risk is already a std-dev
    w_bench: np.ndarray  # (n,)
    w_prev: np.ndarray  # (n,)
    has_prev_weights: bool  # False -> w_prev is a zero-filled default, not real data
    tradable: np.ndarray  # (n,) bool
    industry: pd.Series | None  # symbol -> code, aligned to `stocks`
    buckets: pd.Series | None  # symbol -> bucket label, aligned to `stocks`
    mcap: np.ndarray | None  # (n,)


def build_problem_data(
    cs: ConstraintSet,
    alpha: pd.Series,
    risk_model: RiskModel,
    benchmark_weights: pd.Series | None,
    prev_weights: pd.Series | None,
    tradable: pd.Series | None,
    industry: pd.Series | None,
    buckets: pd.Series | None,
    mcap: pd.Series | None,
) -> ProblemData:
    """Align every input to ``alpha.index`` and fail fast on missing data
    that a configured constraint field needs but the caller didn't pass."""
    stocks = alpha.index
    n = len(stocks)
    if n == 0:
        msg = "alpha is empty — nothing to build a portfolio over"
        raise ValueError(msg)

    missing_exposure = stocks.difference(risk_model.exposures.index)
    if len(missing_exposure) > 0:
        msg = (
            f"risk_model.exposures is missing {len(missing_exposure)} symbol(s) "
            f"present in alpha, e.g. {list(missing_exposure[:5])}"
        )
        raise ValueError(msg)

    factor_names = list(risk_model.exposures.columns)
    style_cols, _ = split_factor_groups(factor_names)

    B_df = risk_model.exposures.reindex(stocks)
    if B_df.isna().any().any():
        msg = "risk_model.exposures has NaN entries for symbols in the build universe"
        raise ValueError(msg)
    B = B_df.to_numpy(dtype=float)

    Sigma_f = risk_model.factor_cov.reindex(
        index=factor_names, columns=factor_names
    ).to_numpy(dtype=float)

    specific = risk_model.specific_risk.reindex(stocks)
    if specific.isna().any():
        msg = (
            "risk_model.specific_risk is missing entries for symbols in the "
            "build universe"
        )
        raise ValueError(msg)
    sqrt_delta = specific.to_numpy(dtype=float)

    has_bench = benchmark_weights is not None
    w_bench = (
        benchmark_weights.reindex(stocks, fill_value=0.0).to_numpy(dtype=float)
        if benchmark_weights is not None
        else np.zeros(n)
    )
    w_prev = (
        prev_weights.reindex(stocks, fill_value=0.0).to_numpy(dtype=float)
        if prev_weights is not None
        else np.zeros(n)
    )
    trad = (
        tradable.reindex(stocks, fill_value=True).to_numpy(dtype=bool)
        if tradable is not None
        else np.ones(n, dtype=bool)
    )
    industry_aligned = industry.reindex(stocks) if industry is not None else None
    buckets_aligned = buckets.reindex(stocks) if buckets is not None else None
    mcap_arr = mcap.reindex(stocks).to_numpy(dtype=float) if mcap is not None else None

    if cs.constituent_min is not None and not has_bench:
        msg = "constraints.constituent_min is set but benchmark_weights was not passed to build()"
        raise ValueError(msg)
    if cs.bucket_fit is not None and buckets_aligned is None:
        msg = "constraints.bucket_fit is set but buckets was not passed to build()"
        raise ValueError(msg)
    if (
        cs.industry_dev is not None or cs.industry_overrides
    ) and industry_aligned is None:
        msg = (
            "constraints.industry_dev/industry_overrides is set but industry "
            "was not passed to build()"
        )
        raise ValueError(msg)
    if cs.mcap_bounds is not None and mcap_arr is None:
        msg = "constraints.mcap_bounds is set but mcap was not passed to build()"
        raise ValueError(msg)

    return ProblemData(
        stocks=stocks,
        n=n,
        alpha=alpha.to_numpy(dtype=float),
        B=B,
        factor_names=factor_names,
        style_cols=style_cols,
        Sigma_f=Sigma_f,
        sqrt_delta=sqrt_delta,
        w_bench=w_bench,
        w_prev=w_prev,
        has_prev_weights=prev_weights is not None,
        tradable=trad,
        industry=industry_aligned,
        buckets=buckets_aligned,
        mcap=mcap_arr,
    )


def factor_risk_expr(
    x: Any,
    exposures: np.ndarray,
    factor_cov: np.ndarray,
    sqrt_delta: np.ndarray,
    cp: Any,
) -> Any:
    """``x' Sigma x`` expanded via the factor structure — O(n*k), not O(n^2).

    ``Sigma = exposures @ factor_cov @ exposures.T + diag(sqrt_delta**2)``,
    so::

        x' Sigma x = quad_form(exposures.T @ x, factor_cov) + sum((sqrt_delta * x)**2)
                     \\_____________ k x k, k~40 ____________/  \\__ diagonal, O(n) __/
    """
    return cp.quad_form(exposures.T @ x, factor_cov) + cp.sum_squares(
        cp.multiply(sqrt_delta, x)
    )


def _style_matrix(data: ProblemData) -> np.ndarray:
    idx = [data.factor_names.index(c) for c in data.style_cols]
    return data.B[:, idx]


def _align_cap(cap: float | pd.Series, stocks: pd.Index) -> np.ndarray | float:
    if isinstance(cap, pd.Series):
        aligned = cap.reindex(stocks)
        if aligned.isna().any():
            missing = aligned[aligned.isna()].index.tolist()
            msg = (
                f"abs_stock_cap Series is missing {len(missing)} symbol(s) in "
                f"the build universe, e.g. {missing[:5]}"
            )
            raise ValueError(msg)
        return aligned.to_numpy(dtype=float)
    return float(cap)


def _floor_cap_constraints(cs: ConstraintSet, data: ProblemData, w: Any) -> list[Any]:
    cons = [w >= cs.abs_stock_floor]
    if cs.abs_stock_cap is not None:
        cons.append(w <= _align_cap(cs.abs_stock_cap, data.stocks))
    return cons


def _style_bounds_constraints(
    cs: ConstraintSet, data: ProblemData, a: Any
) -> list[Any]:
    B_style = _style_matrix(data)
    style_cols = data.style_cols
    sb = cs.style_bounds
    assert sb is not None  # noqa: S101 — only called when style_bounds is set
    if isinstance(sb, dict):
        default = sb.get("*")
        bounds = []
        for name in style_cols:
            b = sb.get(name, default)
            if b is None:
                msg = (
                    f"style_bounds has no entry for factor {name!r} and no "
                    "'*' wildcard default was provided"
                )
                raise ValueError(msg)
            bounds.append(b)
        bounds_arr = np.array(bounds, dtype=float)
    else:
        bounds_arr = np.full(len(style_cols), float(sb))
    expr = B_style.T @ a
    return [expr <= bounds_arr, expr >= -bounds_arr]


def _industry_dummy_matrix(
    industry: pd.Series, stocks: pd.Index
) -> tuple[np.ndarray, list[str]]:
    codes = sorted(industry.dropna().unique().tolist())
    H = np.zeros((len(stocks), len(codes)))
    for j, code in enumerate(codes):
        H[:, j] = (industry == code).to_numpy(dtype=float)
    return H, codes


def _industry_constraints(cs: ConstraintSet, data: ProblemData, a: Any) -> list[Any]:
    assert data.industry is not None  # noqa: S101 — guaranteed by build_problem_data
    H, codes = _industry_dummy_matrix(data.industry, data.stocks)
    overrides = cs.industry_overrides or {}
    expr = H.T @ a
    cons = []
    for j, code in enumerate(codes):
        if code in overrides:
            lo, hi = overrides[code]
        elif cs.industry_dev is not None:
            lo, hi = -cs.industry_dev, cs.industry_dev
        else:
            continue
        cons.append(expr[j] <= hi)
        cons.append(expr[j] >= lo)
    return cons


def _constituent_constraints(cs: ConstraintSet, data: ProblemData, w: Any) -> list[Any]:
    m = (data.w_bench > 0).astype(float)
    return [m @ w >= cs.constituent_min]


def _bucket_fit_constraints(cs: ConstraintSet, data: ProblemData, w: Any) -> list[Any]:
    assert data.buckets is not None  # noqa: S101 — guaranteed by build_problem_data
    assert cs.bucket_fit is not None  # noqa: S101 — only called when bucket_fit is set
    codes = sorted(data.buckets.dropna().unique().tolist())
    cons = []
    for code in codes:
        mask = (data.buckets == code).to_numpy(dtype=float)
        target = float((mask * data.w_bench).sum())
        expr = mask @ w
        cons.append(expr <= target + cs.bucket_fit)
        cons.append(expr >= target - cs.bucket_fit)
    return cons


def _frozen_constraints(data: ProblemData, w: Any) -> list[Any]:
    idx = np.where(~data.tradable)[0].tolist()
    if not idx:
        return []
    return [w[idx] == data.w_prev[idx]]


def _blacklist_constraints(cs: ConstraintSet, data: ProblemData, w: Any) -> list[Any]:
    if not cs.blacklist:
        return []
    idx = [i for i, s in enumerate(data.stocks) if s in cs.blacklist]
    if not idx:
        return []
    return [w[idx] == 0]


def _mcap_bounds_constraints(cs: ConstraintSet, data: ProblemData, w: Any) -> list[Any]:
    if cs.mcap_bounds is None:
        return []
    assert data.mcap is not None  # noqa: S101 — guaranteed by build_problem_data
    lo, hi = cs.mcap_bounds
    excluded = np.where(np.isnan(data.mcap) | (data.mcap < lo) | (data.mcap > hi))[
        0
    ].tolist()
    if not excluded:
        return []
    return [w[excluded] == 0]


def build_constraint_groups(
    cs: ConstraintSet, data: ProblemData, w: Any, a: Any, cp: Any
) -> list[tuple[str, list[Any]]]:
    """Translate every ``ConstraintSet`` field into a named group of cvxpy
    constraints. Grouping (rather than a flat list) is what lets
    ``diagnostics.diagnose_infeasibility`` drop one field's worth of
    constraints at a time."""
    groups: list[tuple[str, list[Any]]] = [
        ("budget", [cp.sum(w) == 1]),
        ("floor_cap", _floor_cap_constraints(cs, data, w)),
    ]

    if cs.active_stock_dev is not None:
        groups.append(
            ("active_stock_dev", [a <= cs.active_stock_dev, a >= -cs.active_stock_dev])
        )
    if cs.style_bounds is not None:
        groups.append(("style_bounds", _style_bounds_constraints(cs, data, a)))
    if cs.industry_dev is not None or cs.industry_overrides:
        groups.append(("industry_dev", _industry_constraints(cs, data, a)))
    if cs.constituent_min is not None:
        groups.append(("constituent_min", _constituent_constraints(cs, data, w)))
    if cs.bucket_fit is not None:
        groups.append(("bucket_fit", _bucket_fit_constraints(cs, data, w)))
    if cs.turnover_limit is not None and data.has_prev_weights:
        # Undefined (and, worse, spuriously infeasible against a phantom
        # all-zero baseline — a first/cold-start allocation with no prior
        # portfolio would need to "turn over" its entire budget) without a
        # real prev_weights to measure against. Matches the T2 legacy
        # optimizer, which gated this same constraint on
        # `prev_weights is not None`.
        groups.append(
            ("turnover_limit", [cp.norm1(w - data.w_prev) / 2 <= cs.turnover_limit])
        )
    if cs.te_target is not None:
        te_expr = factor_risk_expr(a, data.B, data.Sigma_f, data.sqrt_delta, cp)
        groups.append(("te_target", [te_expr <= cs.te_target**2]))

    frozen = _frozen_constraints(data, w)
    if frozen:
        groups.append(("frozen_non_tradable", frozen))
    blacklist_cons = _blacklist_constraints(cs, data, w)
    if blacklist_cons:
        groups.append(("blacklist", blacklist_cons))
    mcap_cons = _mcap_bounds_constraints(cs, data, w)
    if mcap_cons:
        groups.append(("mcap_bounds", mcap_cons))

    return groups


def build_objective(
    cs: ConstraintSet, data: ProblemData, w: Any, a: Any, cp: Any
) -> tuple[Any, list[tuple[str, list[Any]]]]:
    """Build the ``cp.Maximize`` objective plus any extra named constraint
    groups the objective's convex reformulation needs (§4.5):

    - ``utility``:   risk penalty lives in the objective, no extra constraint.
    - ``alpha_max``: ``max alpha'w s.t. TE <= te_target`` — the TE bound is
      already emitted as the general ``te_target`` group by
      ``build_constraint_groups`` (it's the same constraint either way), so
      this only validates that ``te_target`` was actually set.
    - ``sharpe``:    "fixed risk budget, maximize alpha" — the classic
      convex substitute for the fractional Sharpe objective. Budget is
      ``te_target**2`` when given (dual-purposing the same field), else a
      default of ``1.0`` since the field is optional for this objective in
      the T3 nine-manager table (quant manager 量派's neutral long leg has
      no ``te_target``). Emitted as an extra named group so
      diagnostics/relaxation can see it.
    """
    B, Sigma_f, sqrt_delta = data.B, data.Sigma_f, data.sqrt_delta

    tc_expr: Any = 0
    if cs.tc_penalty_l1:
        tc_expr = tc_expr + cs.tc_penalty_l1 * cp.norm1(w - data.w_prev)
    if cs.tc_penalty_l2:
        tc_expr = tc_expr + cs.tc_penalty_l2 * cp.sum_squares(w - data.w_prev)

    style_pen_expr: Any = 0
    if cs.style_penalty is not None:
        B_style = _style_matrix(data)
        style_pen_expr = cs.style_penalty * cp.sum_squares(B_style.T @ a)

    if cs.objective == "utility":
        risk_w = factor_risk_expr(w, B, Sigma_f, sqrt_delta, cp)
        objective = cp.Maximize(
            data.alpha @ w
            - (cs.risk_aversion / 2.0) * risk_w
            - tc_expr
            - style_pen_expr
        )
        return objective, []

    if cs.objective == "alpha_max":
        if cs.te_target is None:
            msg = "objective='alpha_max' requires te_target to define the risk budget"
            raise ValueError(msg)
        objective = cp.Maximize(data.alpha @ w - tc_expr - style_pen_expr)
        return objective, []

    if cs.objective == "sharpe":
        risk_w = factor_risk_expr(w, B, Sigma_f, sqrt_delta, cp)
        budget = cs.te_target**2 if cs.te_target is not None else 1.0
        objective = cp.Maximize(data.alpha @ w - tc_expr - style_pen_expr)
        return objective, [("objective_risk_budget", [risk_w <= budget])]

    # Unreachable under the Literal type, but objective isn't runtime-checked
    # by dataclasses (see tests/contract/test_constraint_set.py::
    # test_invalid_objective_rejected) — validate_constraint_set() is the
    # actual gate; this is defense in depth for a ConstraintSet built
    # without going through it.
    msg = f"unknown objective {cs.objective!r}"  # type: ignore[unreachable]
    raise ValueError(msg)


__all__ = [
    "COUNTRY_FACTOR_NAME",
    "INDUSTRY_PREFIX",
    "ProblemData",
    "build_constraint_groups",
    "build_objective",
    "build_problem_data",
    "factor_risk_expr",
    "requires_conic_solver",
    "split_factor_groups",
]
