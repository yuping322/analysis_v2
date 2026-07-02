"""analysis_v2.evaluation — 因子评估模块

Sub-modules:
    statistics  — Layer-1: IC, FDR, DSR, orthogonality, scoring (pure stats)
    reporting   — Layer-1â2: factor report, certificate, evaluation backtest
    gates       — Gate framework (quality-gate, OOS, FDR, DSR, â¦)
    cli         — CLI tools

Prefer sub-module imports for new code:
    from analysis_v2.evaluation.statistics import QualityGate
    from analysis_v2.evaluation.reporting import UnifiedEvaluator

Backward-compatible re-exports from the package root are maintained below.
"""

from __future__ import annotations

# ── 统一 API（推荐入口） ────────────────────────────────────
from .reporting.unified import UnifiedEvaluator
from .gates import Gate, GateRegistry, register_gate
from .unified_types import FactorCertificate, FactorSpec, UnifiedConfig

# ── 面板工具（旧式导入兼容，频繁使用） ─────────────────
from .panel_utils import (
    align_panels, build_factor_panel, build_returns_panel,
    multiindex_to_panel, panel_to_multiindex,
)

# ── 统计类 ──────────────────────────────────────────────────
from .statistics import (
    # 类型
    ICResult, GroupReturnResult, StabilityResult, CapacityResult,
    QualityGateResult, FactorScore, FactorMetadata, EvaluationResult,
    # 统计引擎
    QualityGate, quantize_factor,
    FactorScorer, FactorSelector, compute_ic_weight, rank_factors,
    FactorMonitor, FactorRegistry, FDRController,
    OverfittingDetector, AdversarialValidator, AntiOverfitDetector,
    FactorCandidate, CapacityAnalysis,
    # 审计
    check_parquet_status, run_audit, verify_factors_registered,
    BatchAuditResult, run_batch_audit,
    PITAuditResult, run_pit_audit,
    # IC / 正交
    NeutralizedICResult, compute_neutralized_ic,
    OrthogonalityResult, compute_orthogonality, compute_orthogonality_single,
    run_stability_audit,
    # 因子相关性 / 收益
    FactorCorrelationResult, effective_number_of_bets, partial_ic,
    run_correlation_report,
    compute_factor_returns, print_returns_report,
    # 因子家族
    ALL_FACTORS, FACTOR_TO_FAMILY, FAMILY_MAP, FAMILY_DECAY_SPEED,
    build_auto_family_map, classify_column, get_factor_family,
    get_family_factors, merge_family_maps, validate_family_map,
    # 商业对比
    compute_batch_factors, get_all_symbols, get_parquet_files,
    run_compute_and_compare,
    # 市值分层 / 容量
    analyze_cap_stratification, bt_cap_split, load_market_cap_from_cache,
    estimate_strategy_capacity, estimate_trade_capacity_from_factor,
    strategy_concentration_risk,
    # 因子质量
    run_basic_validation, run_comprehensive_validation,
    run_factor_cleaning_verification, run_multi_date_comparison,
    # 更多类型
    AdversarialResult, AdvTestResult, AlertSeverity,
    AntiOverfitStatsResult, AntiOverfitTestResult,
    DataMiningResult, FDRResult, ICType, MonitoringAlert,
    OutOfSampleResult, OverfittingResult,
    PerformanceComparison, FeatureStability, EconomicRobustness,
    RollingMonitorResult,
)

from .unified_types import (
    GateResult, GateContext,
)

# ── 报告 / 证书 ─────────────────────────────────────────────
from .reporting.oos_certificate import (
    OOSCertificate, OOSGateConfig, OOSValidationConfig, generate_oos_certificate,
)

# ── IC 核心函数（从 core.ic_core 转发） ──────────────────
from analysis_v2.core.ic_core import (
    cross_sectional_ic, cross_sectional_ic_long,
    ic_decay, ic_half_life, ic_ir, ic_mean,
    ic_positive_ratio, ic_significance, ic_std, ic_summary,
)
from analysis_v2.visualization.charts.factor_ic import plot_ic_timeseries


# ════════════════════════════════════════════════════════════════
# __all__ — 推荐公开 API
# ════════════════════════════════════════════════════════════════
__all__ = [
    # 统一入口
    "UnifiedEvaluator", "FactorSpec", "FactorCertificate", "UnifiedConfig",
    # Gate 系统
    "Gate", "GateRegistry", "register_gate",
    # 常用统计类
    "QualityGate", "quantize_factor", "FactorMonitor", "FactorScorer",
    "FactorSelector", "compute_ic_weight", "rank_factors", "FactorRegistry",
    "FDRController", "OverfittingDetector", "AdversarialValidator",
    "AntiOverfitDetector", "FactorCandidate", "CapacityAnalysis",
    # 常用类型
    "ICResult", "GroupReturnResult", "StabilityResult", "CapacityResult",
    "QualityGateResult", "FactorScore", "FactorMetadata", "EvaluationResult",
    "GateResult", "GateContext",
    # 面板工具
    "align_panels", "build_factor_panel", "build_returns_panel",
    "multiindex_to_panel", "panel_to_multiindex",
    # 报告/证书
    "OOSCertificate", "OOSGateConfig", "OOSValidationConfig", "generate_oos_certificate",
]


# ════════════════════════════════════════════════════════════════
# Lazy imports — 后向兼容 + 重型依赖延迟加载
# ════════════════════════════════════════════════════════════════
#
# NOTE: entries already in direct imports above are NOT duplicated here.
# Python resolves ``from evaluation import X`` from the module namespace first,
# so ``__getattr__`` below is only called for names NOT in ``globals()``.

_LAZY: dict[str, tuple[str, str, bool]] = {
    # ── 废弃（使用 FactorCertificate / UnifiedEvaluator） ──
    "FactorEvaluationCertificate": (".reporting.certificate", "FactorEvaluationCertificate", True),
    "BatchEvaluationReport": (".reporting.certificate", "BatchEvaluationReport", True),
    "BatchState": (".statistics.eval_directory", "BatchState", True),
    "EvalDirectory": (".statistics.eval_directory", "EvalDirectory", True),
    "create_tear_sheet": (".reporting.reporting", "create_tear_sheet", True),
    "create_summary_table": (".reporting.reporting", "create_summary_table", True),
    # ── 内部 fast-path（废弃） ──
    "fast_ic_eval": (".statistics.fast_batch_evaluator", "fast_ic_eval", True),
    "load_raw_data": (".statistics.fast_batch_evaluator", "load_raw_data", True),
    "run_factor_pool": (".statistics.fast_batch_evaluator", "run_factor_pool", True),
    # ── 重型/可选依赖（不直接导入以避免引入重型依赖到模块加载路径） ──
    "TraceResult": (".statistics.trace", "TraceResult", False),
    "trace_snapshot": (".statistics.trace", "trace_snapshot", False),
    "CandidatePackage": (".reporting.package_protocol", "CandidatePackage", False),
    "CandidatePackageManifest": (".reporting.package_protocol", "CandidatePackageManifest", False),
    "CertificatePackage": (".reporting.package_protocol", "CertificatePackage", False),
    "PackageIO": (".reporting.package_protocol", "PackageIO", False),
    # ── 旧式别名（未直接导入但仍有消费者） ──
    "compute_factor_correlation": (".statistics.factor_correlation", "compute_factor_correlation", False),
    "compute_factor_orthogonality": (".statistics.factor_correlation", "compute_factor_orthogonality", False),
}


def __getattr__(name: str):
    import importlib
    import warnings as _w  # inline: only needed when lazy-loading deprecated names

    if name in _LAZY:
        mod_path, attr_name, is_deprecated = _LAZY[name]
        if is_deprecated:
            _w.warn(
                f"{name} is deprecated — use the equivalent from "
                "analysis_v2.evaluation.reporting / statistics instead. "
                "This will be removed in v2.0.",
                DeprecationWarning, stacklevel=2,
            )
        mod = importlib.import_module(mod_path, __package__)
        return getattr(mod, attr_name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
