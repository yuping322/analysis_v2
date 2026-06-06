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
    evaluation.data_quality  - 数据质量校验 + 评分
    evaluation.composite     - 复合因子构建
    evaluation.cli           - CLI 工具
    evaluation.family_map    - 因子家族映射与自动分类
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
from .adversarial import AdversarialValidator
from .anti_overfit import AntiOverfitDetector
from .audit import (
    check_parquet_status,
    run_audit,
    verify_factors_registered,
)
from .cap_stratification import (
    analyze_cap_stratification,
    bt_cap_split,
    load_market_cap_from_cache,
)
from .capacity_analysis import (
    CapacityAnalysis,
    estimate_strategy_capacity,
    estimate_trade_capacity_from_factor,
    strategy_concentration_risk,
)
from .core import Evaluator
from .factor_comparison.commercial_compare import (
    compute_batch_factors,
    get_all_symbols,
    get_parquet_files,
    run_compute_and_compare,
)
from .factor_correlation import (
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    effective_number_of_bets,
    partial_ic,
    run_correlation_report,
)
from .factor_quality import (
    run_basic_validation,
    run_comprehensive_validation,
    run_factor_cleaning_verification,
    run_multi_date_comparison,
)
from .factor_returns import (
    compute_factor_returns,
    print_returns_report,
)
from .family_map import (
    ALL_FACTORS,
    FACTOR_TO_FAMILY,
    FAMILY_DECAY_SPEED,
    FAMILY_MAP,
    build_auto_family_map,
    classify_column,
    get_factor_family,
    get_family_factors,
    merge_family_maps,
    validate_family_map,
)
from .fast_batch_evaluator import fast_ic_eval, load_raw_data, run_factor_pool
from .fdr import FDRController
from .ic_stability import run_stability_audit
from .monitoring import FactorMonitor
from .overfitting import OverfittingDetector
from .panel_utils import (
    align_panels,
    build_factor_panel,
    build_returns_panel,
    multiindex_to_panel,
    panel_to_multiindex,
)
from .quality_gate import QualityGate, quantize_factor
from .registry import FactorRegistry
from .reporting import create_summary_table, create_tear_sheet, plot_ic_timeseries
from .scoring import FactorScorer, FactorSelector, compute_ic_weight, rank_factors

try:
    from .trace import TraceResult, trace_snapshot
except ImportError:
    pass
from .types import (
    AdversarialResult,
    AdvTestResult,
    AlertSeverity,
    AntiOverfitStatsResult,
    AntiOverfitTestResult,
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
    "ALL_FACTORS",
    "FACTOR_TO_FAMILY",
    "FAMILY_DECAY_SPEED",
    "FAMILY_MAP",
    "AdvTestResult",
    "AdversarialResult",
    "AdversarialValidator",
    "AlertSeverity",
    "AntiOverfitDetector",
    "AntiOverfitStatsResult",
    "AntiOverfitTestResult",
    "CapacityAnalysis",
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
    "TraceResult",
    "align_panels",
    "analyze_cap_stratification",
    "build_auto_family_map",
    "build_factor_panel",
    "build_returns_panel",
    "check_parquet_status",
    "classify_column",
    "composite_mod",
    "compute_batch_factors",
    "compute_factor_correlation",
    "compute_factor_orthogonality",
    "compute_factor_returns",
    "compute_ic_weight",
    "create_summary_table",
    "create_tear_sheet",
    "cross_sectional_ic",
    "cross_sectional_ic_long",
    "data_quality_mod",
    "effective_number_of_bets",
    "estimate_strategy_capacity",
    "estimate_trade_capacity_from_factor",
    "fast_ic_eval",
    "get_all_symbols",
    "get_factor_family",
    "get_family_factors",
    "get_parquet_files",
    "ic_decay",
    "ic_half_life",
    "ic_ir",
    "ic_mean",
    "ic_positive_ratio",
    "ic_significance",
    "ic_std",
    "ic_summary",
    "load_market_cap_from_cache",
    "load_raw_data",
    "merge_family_maps",
    "multiindex_to_panel",
    "panel_to_multiindex",
    "partial_ic",
    "plot_ic_timeseries",
    "print_returns_report",
    "rank_factors",
    "run_audit",
    "run_basic_validation",
    "run_comprehensive_validation",
    "run_compute_and_compare",
    "run_correlation_report",
    "run_factor_cleaning_verification",
    "run_factor_pool",
    "run_multi_date_comparison",
    "run_stability_audit",
    "strategy_concentration_risk",
    "trace_snapshot",
    "validate_family_map",
    "verify_factors_registered",
]
