"""
analysis_v2.evaluation — 因子评估与分析模块

核心 API:
    Evaluator             - 因子评估统一入口（已废弃，使用 UnifiedEvaluator）
    EvaluationResult      - 评估结果
    FactorScorer          - 综合评分器
    FactorSelector        - 因子筛选器
    QualityGate           - 质量检验门（无 vectorbt 依赖）
    FactorRegistry        - 因子库管理
    FactorMonitor         - 生产监控
    FDRController         - FDR校正
    OverfittingDetector   - 过拟合检测
    create_tear_sheet     - 可视化报告
    build_factor_panel    - 构建因子面板
    align_panels          - 对齐数据面板
    UnifiedEvaluator    - 统一评估入口
    FactorSpec          - 统一输入描述
    FactorCertificate   - 统一输出证书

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
from .batch_audit import BatchAuditResult, run_batch_audit
from .cap_stratification import (
    analyze_cap_stratification,
    bt_cap_split,
    load_market_cap_from_cache,
)
from .candidate import FactorCandidate
from .capacity_analysis import (
    CapacityAnalysis,
    estimate_strategy_capacity,
    estimate_trade_capacity_from_factor,
    strategy_concentration_risk,
)
from .certificate import BatchEvaluationReport, FactorEvaluationCertificate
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
from .eval_directory import BatchState, EvalDirectory
from .fdr import FDRController
from .ic_stability import run_stability_audit
from .monitoring import FactorMonitor
from .neutralized_ic import NeutralizedICResult, compute_neutralized_ic
from .oos_certificate import OOSCertificate, OOSGateConfig, OOSValidationConfig, generate_oos_certificate
from .orthogonality import OrthogonalityResult, compute_orthogonality, compute_orthogonality_single
from .pit_audit import PITAuditResult, run_pit_audit
from .package_protocol import (
    CandidatePackage,
    CandidatePackageManifest,
    CertificatePackage,
    PackageIO,
)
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
from .gates import Gate, GateRegistry, register_gate
from .unified import UnifiedEvaluator
from .unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)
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
    "BatchAuditResult",
    "BatchEvaluationReport",
    "BatchState",
    "CapacityAnalysis",
    "CapacityResult",
    "CandidatePackage",
    "CandidatePackageManifest",
    "CertificatePackage",
    "DataMiningResult",
    "EconomicRobustness",
    "EvalDirectory",
    "EvaluationResult",
    "FactorCandidate",
    "FactorEvaluationCertificate",
    "FDRController",
    "FDRResult",
    "FactorCorrelationResult",
    "FactorMetadata",
    "FactorMonitor",
    "FactorRegistry",
    "FactorScore",
    "FactorScorer",
    "FactorSelector",
    "FactorCertificate",
    "FactorSpec",
    "FeatureStability",
    "Gate",
    "GateContext",
    "GateRegistry",
    "GateResult",
    "GroupReturnResult",
    "ICResult",
    "ICType",
    "MonitoringAlert",
    "NeutralizedICResult",
    "OOSCertificate",
    "OrthogonalityResult",
    "OOSGateConfig",
    "OOSValidationConfig",
    "OutOfSampleResult",
    "OverfittingDetector",
    "OverfittingResult",
    "PerformanceComparison",
    "QualityGate",
    "QualityGateResult",
    "RollingMonitorResult",
    "StabilityResult",
    "align_panels",
    "analyze_cap_stratification",
    "build_auto_family_map",
    "build_factor_panel",
    "build_returns_panel",
    "check_parquet_status",
    "classify_column",
    "composite_mod",
    "compute_batch_factors",
    "compute_neutralized_ic",
    "compute_orthogonality",
    "compute_orthogonality_single",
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
    "generate_oos_certificate",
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
    "PackageIO",
    "panel_to_multiindex",
    "partial_ic",
    "PITAuditResult",
    "plot_ic_timeseries",
    "print_returns_report",
    "rank_factors",
    "register_gate",
    "run_audit",
    "run_batch_audit",
    "run_basic_validation",
    "run_comprehensive_validation",
    "run_compute_and_compare",
    "run_correlation_report",
    "run_factor_cleaning_verification",
    "run_factor_pool",
    "run_multi_date_comparison",
    "run_pit_audit",
    "run_stability_audit",
    "strategy_concentration_risk",
    "trace_snapshot",
    "UnifiedConfig",
    "UnifiedEvaluator",
    "validate_family_map",
    "verify_factors_registered",
]

# ── Lazy imports (vectorbt-dependent, may fail in some environments) ──

def __getattr__(name: str):
    """Lazy-load heavy/optional submodules to avoid vectorbt/numba import crash."""
    _lazy = {
        "Evaluator": ".core",
        "FullEvaluationConfig": ".full_evaluator",
        "FullFactorEvaluator": ".full_evaluator",
        "TraceResult": ".trace",
        "trace_snapshot": ".trace",
        "BatchState": ".eval_directory",
        "EvalDirectory": ".eval_directory",
        "CandidatePackage": ".package_protocol",
        "CandidatePackageManifest": ".package_protocol",
        "CertificatePackage": ".package_protocol",
        "PackageIO": ".package_protocol",
    }
    if name in _lazy:
        import importlib
        mod = importlib.import_module(_lazy[name], __package__)
        return getattr(mod, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


# Also re-export these from the lazy-loaded modules so they're available
# when someone does `from analysis_v2.evaluation import X`
_lazy_reexport = [
    "FullEvaluationConfig",
    "FullFactorEvaluator",
    "TraceResult",
    "trace_snapshot",
    "BatchState",
    "EvalDirectory",
    "CandidatePackage",
    "CandidatePackageManifest",
    "CertificatePackage",
    "PackageIO",
]
for _name in _lazy_reexport:
    if _name not in __all__:
        __all__.append(_name)
