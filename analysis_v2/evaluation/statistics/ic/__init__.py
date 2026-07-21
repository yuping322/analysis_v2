"""statistics.ic — IC / 相关性 / 正交性 主题包。

回答"预测力多强、是否雷同"：中性化 IC、条件 IC、滚动 IC 稳定性、
因子相关性矩阵、正交性检验、因子收益归因。
"""

from __future__ import annotations

from .conditional_ic import (
    FactorScanResult,
    build_eligibility_mask,
    compute_conditional_ic,
    scan_factor_library,
)
from .factor_correlation import (
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    compute_rank_ic,
    dedup_by_correlation,
    effective_number_of_bets,
    partial_ic,
    run_correlation_report,
)
from .factor_returns import compute_factor_returns, print_returns_report
from .ic_stability import run_stability_audit
from .neutralized_ic import NeutralizedICResult, compute_neutralized_ic
from .orthogonality import (
    OrthogonalityResult,
    compute_orthogonality,
    compute_orthogonality_single,
)
from .rolling_ic import RollingICResult, RollingICTest

__all__ = [
    "FactorCorrelationResult",
    "FactorScanResult",
    "NeutralizedICResult",
    "OrthogonalityResult",
    "RollingICResult",
    "RollingICTest",
    "build_eligibility_mask",
    "compute_conditional_ic",
    "compute_factor_correlation",
    "compute_factor_orthogonality",
    "compute_factor_returns",
    "compute_neutralized_ic",
    "compute_orthogonality",
    "compute_orthogonality_single",
    "compute_rank_ic",
    "dedup_by_correlation",
    "effective_number_of_bets",
    "partial_ic",
    "print_returns_report",
    "run_correlation_report",
    "run_stability_audit",
    "scan_factor_library",
]
