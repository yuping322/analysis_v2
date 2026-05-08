"""
analysis_v2.evaluation — 因子评估与分析模块

核心 API:
    Evaluator             - 因子评估统一入口
    EvaluationResult      - 评估结果
    FactorScorer          - 综合评分器
    FactorSelector        - 因子筛选器
    QualityGate           - 质量检验门
    FactorRegistry        - 因子库管理
    FactorMonitor         - 生产监控
    FDRController         - FDR校正
    OverfittingDetector   - 过拟合检测
    create_tear_sheet     - 可视化报告
    build_factor_panel    - 构建因子面板
    align_panels          - 对齐数据面板

子模块:
    evaluation.data_quality  - 数据质量校验
    evaluation.composite     - 复合因子构建
    evaluation.cli           - CLI 工具
    evaluation.quality       - 数据质量评分
"""
from __future__ import annotations


from .core import Evaluator
from .data import align_panels, build_factor_panel, build_returns_panel, multiindex_to_panel, panel_to_multiindex
from .fdr import FDRController
from .monitoring import FactorMonitor
from .overfitting import OverfittingDetector
from ..core.ic_core import (
    ic_half_life,
    cross_sectional_ic_long,
    ic_summary,
    cross_sectional_ic,
    ic_mean,
    ic_std,
    ic_ir,
    ic_positive_ratio,
    ic_significance,
    ic_decay,
)
from .quality_gate import QualityGate, quantize_factor
from .registry import FactorRegistry
from .reporting import create_summary_table, create_tear_sheet, plot_ic_timeseries
from .scoring import FactorScorer, FactorSelector, compute_ic_weight, rank_factors
from .types import (
    AlertSeverity,
    CapacityResult,
    DataMiningResult,
    EconomicRobustness,
    EvaluationResult,
    FactorMetadata,
    FactorScore,
    FDRResult,
    FeatureStability,
    GroupReturnResult,
    ICResult,
    ICType,
    MonitoringAlert,
    OutOfSampleResult,
    OverfittingResult,
    PerformanceComparison,
    QualityGateResult,
    RollingMonitorResult,
    StabilityResult,
)

from . import composite as composite_mod
from . import data_quality as data_quality_mod

__all__ = [
    "Evaluator", "EvaluationResult", "FactorScorer", "FactorSelector",
    "QualityGate", "FactorRegistry", "FactorMonitor", "FDRController",
    "OverfittingDetector",
    "align_panels", "build_factor_panel", "build_returns_panel",
    "create_tear_sheet", "create_summary_table", "plot_ic_timeseries",
    "ic_half_life", "cross_sectional_ic", "cross_sectional_ic_long",
    "ic_summary", "ic_mean", "ic_std", "ic_ir", "ic_positive_ratio",
    "ic_significance", "ic_decay", "quantize_factor", "compute_ic_weight", "rank_factors",
    "multiindex_to_panel", "panel_to_multiindex",
    "FactorMetadata", "FactorScore", "ICResult", "ICType",
    "GroupReturnResult", "StabilityResult", "CapacityResult",
    "QualityGateResult", "RollingMonitorResult",
    "FDRResult", "DataMiningResult", "OutOfSampleResult",
    "PerformanceComparison", "FeatureStability", "EconomicRobustness",
    "OverfittingResult", "MonitoringAlert", "AlertSeverity",
    "data_quality_mod", "composite_mod",
]
