"""evaluation.robustness — 通用因子/策略稳健性评估数学（Layer 1）。

原属 ``ml/platform/evaluators`` 的与 ML 无关的通用评估器，按 ADR-0009 迁出到
evaluation 层，供主链研究闭环与 ml 分数工厂共用（避免 ml 侧另立一套不可比口径）：

- metrics_daily  — 日频 IC/收益指标汇总
- stability      — 滚动稳定性、分年度分析
- bootstrap      — block bootstrap IC 显著性
- capacity       — 容量/AUM 衰减估计
- redundancy     — 因子冗余/有效维度/相关对检测
- walk_forward   — 因子 walk-forward 评估

旧路径 ``analysis_v2.ml.platform.evaluators.<mod>`` 仍可用（re-export shim）。
"""

from __future__ import annotations

from analysis_v2.evaluation.robustness.bootstrap import block_bootstrap_ic_test
from analysis_v2.evaluation.robustness.capacity import estimate_capacity_decay
from analysis_v2.evaluation.robustness.metrics_daily import (
    compute_all_metrics,
    compute_annualized_return,
    compute_ic_series,
    compute_ic_summary,
    compute_sharpe,
)
from analysis_v2.evaluation.robustness.redundancy import (
    FactorAdmissionManager,
    compute_effective_dimension,
    detect_redundant_pairs,
)
from analysis_v2.evaluation.robustness.stability import (
    compute_stability_score,
    rolling_metrics,
)
from analysis_v2.evaluation.robustness.walk_forward import (
    WalkForwardSummary,
    walk_forward_eval,
)

__all__ = [
    "FactorAdmissionManager",
    "WalkForwardSummary",
    "block_bootstrap_ic_test",
    "compute_all_metrics",
    "compute_annualized_return",
    "compute_effective_dimension",
    "compute_ic_series",
    "compute_ic_summary",
    "compute_sharpe",
    "compute_stability_score",
    "detect_redundant_pairs",
    "estimate_capacity_decay",
    "rolling_metrics",
    "walk_forward_eval",
]
