"""ConstraintSet — declarative portfolio constraint contract (T3).

A ``ConstraintSet`` describes a portfolio's feasible region ("what") as a
frozen dataclass: individual-stock deviation, style exposure, industry
deviation, constituent coverage, bucket fit, holdings count, market-cap
blacklist, turnover, and objective type. It says nothing about "how" that
region is solved — no cvxpy, no scipy.optimize, no solver-specific
formulation. That split (constraint description vs. solver) is the whole
point of this module; see
``docs/plans/backend_tasks/T3_constraint_set.md`` and
``docs/design/alpha_backend_detailed_design_20260820.md`` §4.1.

The translation from ``ConstraintSet`` to actual solver expressions
(cvxpy, quadratic programs, ...) is out of scope here — that is T4's job
(``PortfolioBuilder``). **This module must never import a solver package**
(cvxpy, scipy.optimize); ``tests/test_architecture.py`` enforces this.

``validate_constraint_set`` follows the ``validate_*`` pattern established
in ``analysis_v2.core.contracts`` (``ContractError`` on violation): numeric
range checks plus logical mutual-exclusion checks. It is a static,
data-free check — it never touches market data or a solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from analysis_v2.core.contracts import ContractError

__all__ = ["ConstraintSet", "validate_constraint_set"]


@dataclass(frozen=True)
class ConstraintSet:
    """Declarative description of a portfolio's feasible region.

    Field groups mirror the nine managers' product lines (see
    ``docs/plans/backend_tasks/T3_constraint_set.md`` §3.4): benchmark,
    single-stock, style, industry, structural (constituent coverage /
    bucket fit), holdings, trading, and objective.
    """

    # ── 基准 ──
    benchmark: str | None = None  # 指数代码；None = 绝对收益模式

    # ── 个股 ──
    active_stock_dev: float | None = None  # |w - w_b| <= delta
    abs_stock_cap: float | pd.Series | None = None  # 标量或按 symbol 的向量
    abs_stock_floor: float = 0.0

    # ── 风格 ──
    style_bounds: float | dict[str, float] | None = None  # sigma 口径
    style_penalty: float | None = None  # 软惩罚系数；与 bounds 可并用

    # ── 行业 ──
    industry_dev: float | None = None
    industry_overrides: dict[str, tuple[float, float]] | None = None

    # ── 结构 ──
    constituent_min: float | None = None  # 成分股权重占比下限
    bucket_fit: float | None = None  # 分桶权重比例拟合上限（标准差口径）

    # ── 持仓 ──
    min_holdings: int | None = None
    max_holdings: int | None = None
    mcap_bounds: tuple[float, float] | None = None  # 市值上下限（亿元）
    blacklist: frozenset[str] | None = None

    # ── 交易 ──
    turnover_limit: float | None = None
    tc_penalty_l1: float = 0.0
    tc_penalty_l2: float = 0.0

    # ── 目标 ──
    objective: Literal["utility", "sharpe", "alpha_max"] = "utility"
    risk_aversion: float = 1.0
    te_target: float | None = None

    # ── 方向（组件契约的唯一放宽点，见落地方案 §9.5）──
    allow_short: bool = False


_VALID_OBJECTIVES = ("utility", "sharpe", "alpha_max")


def _require_positive(name: str, value: float | None) -> None:
    if value is not None and value <= 0:
        msg = f"ConstraintSet.{name} must be > 0, got {value!r}"
        raise ContractError(msg)


def _require_non_negative(name: str, value: float) -> None:
    if value < 0:
        msg = f"ConstraintSet.{name} must be >= 0, got {value!r}"
        raise ContractError(msg)


def _require_unit_interval(name: str, value: float | None) -> None:
    if value is not None and not (0.0 <= value <= 1.0):
        msg = f"ConstraintSet.{name} must be in [0, 1], got {value!r}"
        raise ContractError(msg)


def _check_abs_stock_cap(cap: float | pd.Series | None) -> None:
    if cap is None:
        return
    if isinstance(cap, pd.Series):
        if cap.empty:
            msg = "ConstraintSet.abs_stock_cap is an empty Series"
            raise ContractError(msg)
        if not (cap > 0).all():
            msg = "ConstraintSet.abs_stock_cap Series must be all > 0"
            raise ContractError(msg)
        return
    _require_positive("abs_stock_cap", cap)


def _check_style_bounds(style_bounds: float | dict[str, float] | None) -> None:
    if style_bounds is None:
        return
    if isinstance(style_bounds, dict):
        if not style_bounds:
            msg = "ConstraintSet.style_bounds dict must not be empty"
            raise ContractError(msg)
        for factor, bound in style_bounds.items():
            if bound <= 0:
                msg = (
                    f"ConstraintSet.style_bounds[{factor!r}] must be > 0, got {bound!r}"
                )
                raise ContractError(msg)
        return
    _require_positive("style_bounds", style_bounds)


def _check_industry_overrides(
    overrides: dict[str, tuple[float, float]] | None,
) -> None:
    if overrides is None:
        return
    if not overrides:
        msg = "ConstraintSet.industry_overrides dict must not be empty"
        raise ContractError(msg)
    for industry, (lo, hi) in overrides.items():
        if lo > hi:
            msg = (
                f"ConstraintSet.industry_overrides[{industry!r}] = ({lo!r}, "
                f"{hi!r}): lower bound must be <= upper bound"
            )
            raise ContractError(msg)


def _check_holdings(cs: ConstraintSet) -> None:
    if cs.min_holdings is not None and cs.min_holdings <= 0:
        msg = f"ConstraintSet.min_holdings must be > 0, got {cs.min_holdings!r}"
        raise ContractError(msg)
    if cs.max_holdings is not None and cs.max_holdings <= 0:
        msg = f"ConstraintSet.max_holdings must be > 0, got {cs.max_holdings!r}"
        raise ContractError(msg)
    if (
        cs.min_holdings is not None
        and cs.max_holdings is not None
        and cs.min_holdings > cs.max_holdings
    ):
        msg = (
            f"ConstraintSet.min_holdings ({cs.min_holdings!r}) must be <= "
            f"max_holdings ({cs.max_holdings!r})"
        )
        raise ContractError(msg)


def _check_mcap_bounds(bounds: tuple[float, float] | None) -> None:
    if bounds is None:
        return
    lo, hi = bounds
    if lo < 0:
        msg = f"ConstraintSet.mcap_bounds lower bound must be >= 0, got {lo!r}"
        raise ContractError(msg)
    if lo > hi:
        msg = (
            f"ConstraintSet.mcap_bounds lower bound ({lo!r}) must be <= "
            f"upper bound ({hi!r})"
        )
        raise ContractError(msg)
    if math.isnan(hi):
        msg = "ConstraintSet.mcap_bounds upper bound must not be NaN"
        raise ContractError(msg)


def _check_benchmark_relative_fields(cs: ConstraintSet) -> None:
    """相对基准的字段（active_stock_dev/industry_dev/constituent_min/
    bucket_fit）只有在设了 benchmark 时才有意义；benchmark=None 是绝对收益
    模式（如 CTA、无基准选股），这些字段必须为 None。"""
    if cs.benchmark is not None:
        return
    offenders = [
        name
        for name, value in (
            ("active_stock_dev", cs.active_stock_dev),
            ("industry_dev", cs.industry_dev),
            ("constituent_min", cs.constituent_min),
            ("bucket_fit", cs.bucket_fit),
        )
        if value is not None
    ]
    if offenders:
        msg = (
            "ConstraintSet.benchmark is None (absolute-return mode) but "
            f"benchmark-relative field(s) are set: {offenders}. "
            "Set benchmark, or clear these fields."
        )
        raise ContractError(msg)


def _check_direction_floor(cs: ConstraintSet) -> None:
    """allow_short 与 abs_stock_floor 的方向一致性：
    - allow_short=True 时，floor 必须为负（否则 w >= 0 仍然禁止做空，
      allow_short 形同虚设）；
    - allow_short=False 时，floor 不得为负（否则默默允许了做空）。
    """
    if cs.allow_short and cs.abs_stock_floor >= 0:
        msg = (
            "ConstraintSet.allow_short=True requires a negative "
            f"abs_stock_floor, got {cs.abs_stock_floor!r}"
        )
        raise ContractError(msg)
    if not cs.allow_short and cs.abs_stock_floor < 0:
        msg = (
            "ConstraintSet.allow_short=False but abs_stock_floor="
            f"{cs.abs_stock_floor!r} < 0 silently permits shorting; "
            "set allow_short=True or use a non-negative floor"
        )
        raise ContractError(msg)


def validate_constraint_set(cs: ConstraintSet) -> ConstraintSet:
    """Static legality check for a ``ConstraintSet`` — no market data, no
    solver. Raises ``ContractError`` on the first violation found.

    Checks:
        - numeric ranges (deviation caps > 0, ratios in [0, 1],
          ``min_holdings <= max_holdings``, ...);
        - logical mutual exclusion (benchmark-relative fields require a
          benchmark; ``allow_short`` and ``abs_stock_floor`` must agree on
          direction).
    """
    if cs.objective not in _VALID_OBJECTIVES:
        msg = f"ConstraintSet.objective must be one of {_VALID_OBJECTIVES}, got {cs.objective!r}"
        raise ContractError(msg)

    _require_positive("active_stock_dev", cs.active_stock_dev)
    _check_abs_stock_cap(cs.abs_stock_cap)

    _check_style_bounds(cs.style_bounds)
    _require_positive("style_penalty", cs.style_penalty)

    _require_positive("industry_dev", cs.industry_dev)
    _check_industry_overrides(cs.industry_overrides)

    _require_unit_interval("constituent_min", cs.constituent_min)
    _require_positive("bucket_fit", cs.bucket_fit)

    _check_holdings(cs)
    _check_mcap_bounds(cs.mcap_bounds)

    if cs.turnover_limit is not None and not (0.0 < cs.turnover_limit <= 1.0):
        msg = (
            f"ConstraintSet.turnover_limit must be in (0, 1], got {cs.turnover_limit!r}"
        )
        raise ContractError(msg)
    _require_non_negative("tc_penalty_l1", cs.tc_penalty_l1)
    _require_non_negative("tc_penalty_l2", cs.tc_penalty_l2)

    _require_positive("risk_aversion", cs.risk_aversion)
    _require_positive("te_target", cs.te_target)

    _check_benchmark_relative_fields(cs)
    _check_direction_floor(cs)

    return cs
