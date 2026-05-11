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

from ..core.ic_core import (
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
)
from . import composite as composite_mod
from . import data_quality as data_quality_mod
from .core import Evaluator
from .data import (
    align_panels,
    build_factor_panel,
    build_returns_panel,
    multiindex_to_panel,
    panel_to_multiindex,
)
from .factor_correlation import (
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    effective_number_of_bets,
    partial_ic,
)
from .factor_quality import run_factor_cleaning_verification
from .fdr import FDRController
from .monitoring import FactorMonitor
from .overfitting import OverfittingDetector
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

__all__ = [
    "AlertSeverity",
    "CapacityResult",
    "DataMiningResult",
    "EconomicRobustness",
    "EvaluationResult",
    "Evaluator",
    "FDRController",
    "FDRResult",
    "FactorCorrelationResult",
    "FactorMetadata",
    "FactorMonitor",
    "FactorRegistry",
    "FactorScore",
    "FactorScorer",
    "FactorSelector",
    "FeatureStability",
    "GroupReturnResult",
    "ICResult",
    "ICType",
    "MonitoringAlert",
    "OutOfSampleResult",
    "OverfittingDetector",
    "OverfittingResult",
    "PerformanceComparison",
    "QualityGate",
    "QualityGateResult",
    "RollingMonitorResult",
    "StabilityResult",
    "align_panels",
    "build_factor_panel",
    "build_returns_panel",
    "composite_mod",
    "compute_factor_correlation",
    "compute_factor_orthogonality",
    "compute_ic_weight",
    "create_summary_table",
    "create_tear_sheet",
    "cross_sectional_ic",
    "cross_sectional_ic_long",
    "data_quality_mod",
    "effective_number_of_bets",
    "ic_decay",
    "ic_half_life",
    "ic_ir",
    "ic_mean",
    "ic_positive_ratio",
    "ic_significance",
    "ic_std",
    "ic_summary",
    "multiindex_to_panel",
    "panel_to_multiindex",
    "partial_ic",
    "plot_ic_timeseries",
    "quantize_factor",
    "rank_factors",
    "run_factor_cleaning_verification",
]
