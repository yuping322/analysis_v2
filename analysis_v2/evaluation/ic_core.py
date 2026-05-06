"""
IC计算核心模块 — 向后兼容重导出

实际实现已移至 core/ic_core.py。
新代码请直接:
    from analysis_v2.core.ic_core import cross_sectional_ic, ...
"""

from analysis_v2.core.ic_core import (
    cross_sectional_ic,
    cross_sectional_ic_long,
    ic_decay,
    ic_half_life,
    ic_ir,
    ic_mean,
    ic_positive_ratio,
    ic_significance,
    ic_std,
    ic_summary,
    multi_period_ic,
)

__all__ = [
    "cross_sectional_ic",
    "cross_sectional_ic_long",
    "ic_mean",
    "ic_std",
    "ic_ir",
    "ic_positive_ratio",
    "ic_significance",
    "ic_decay",
    "ic_half_life",
    "ic_summary",
    "multi_period_ic",
]
