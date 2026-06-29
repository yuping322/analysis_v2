"""四维度组合评估模块

使用:
    from analysis_v2.evaluation.portfolio import (
        DEFENSE, ALPHA, SIZE, THEME,
        build_dimension_panel, evaluate_dimension, render_report,
    )

    # 1) 合成单个维度的 panel
    panel = build_dimension_panel(DEFENSE, start="2023-01-01", end="2024-12-31")

    # 2) IC 评估（含 fast_ic_eval + 子因子去重）
    result = evaluate_dimension(DEFENSE, start="2023-01-01", end="2024-12-31")

    # 3) 渲染报告
    md = render_report([result])
"""

from __future__ import annotations

from .builder import build_dimension_panel, cross_sectional_zscore, mix_dimensions
from .dimensions import (
    ALL_DIMENSIONS,
    ALPHA,
    DEFENSE,
    SIZE,
    THEME,
    get_dimension,
)
from .evaluate import evaluate_all, evaluate_dimension
from .report import render_report
from .types import BuildResult, Dimension, EvaluateResult, SubFactor

__all__ = [
    "ALL_DIMENSIONS",
    "ALPHA",
    "DEFENSE",
    "SIZE",
    "THEME",
    "BuildResult",
    "Dimension",
    "EvaluateResult",
    "SubFactor",
    "build_dimension_panel",
    "cross_sectional_zscore",
    "evaluate_all",
    "evaluate_dimension",
    "get_dimension",
    "mix_dimensions",
    "render_report",
]
