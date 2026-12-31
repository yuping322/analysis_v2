"""[SHIM] evaluation 包根的历史导出兼容层。

evaluation/__init__.py 只保留 ~15 个核心符号的直接导入。这里承接其余的
历史导出（原先 __init__.py 里 `from .statistics import (...)` 的 70+ 项，
以及原 `_LAZY` 字典的全部条目），通过 `evaluation.__getattr__` 惰性解析。

新代码不要 `from analysis_v2.evaluation import X` 依赖这个文件里的符号，
直接从子包导入（本文件每条映射的第一个元素就是新路径）。
"""

from __future__ import annotations

import importlib
import warnings

# 符号名 → (相对/绝对模块路径, 属性名)。
# 模块路径以 "." 开头 = 相对 evaluation 包；否则视为绝对路径。
_COMPAT: dict[str, tuple[str, str]] = {
    # Retired file-based API, implemented by today's panel engine.
    "get_parquet_files": (".pipeline.commercial_compare", "get_parquet_files"),
    "get_all_symbols": (".pipeline.commercial_compare", "get_all_symbols"),
    "compute_batch_factors": (".pipeline.commercial_compare", "compute_batch_factors"),
    "run_compute_and_compare": (".pipeline.commercial_compare", "run_compute_and_compare"),
    # ── statistics 桶（原 evaluation/__init__.py 里 from .statistics import (...) 的全部符号） ──
    "ICResult": (".statistics", "ICResult"),
    "GroupReturnResult": (".statistics", "GroupReturnResult"),
    "StabilityResult": (".statistics", "StabilityResult"),
    "CapacityResult": (".statistics", "CapacityResult"),
    "QualityGateResult": (".statistics", "QualityGateResult"),
    "FactorScore": (".statistics", "FactorScore"),
    "FactorMetadata": (".statistics", "FactorMetadata"),
    "EvaluationResult": (".statistics", "EvaluationResult"),
    "QualityGate": (".statistics", "QualityGate"),
    "quantize_factor": (".statistics", "quantize_factor"),
    "FactorScorer": (".statistics", "FactorScorer"),
    "FactorSelector": (".statistics", "FactorSelector"),
    "compute_ic_weight": (".statistics", "compute_ic_weight"),
    "rank_factors": (".statistics", "rank_factors"),
    "FactorMonitor": (".statistics", "FactorMonitor"),
    "FactorRegistry": (".statistics", "FactorRegistry"),
    "FDRController": (".statistics", "FDRController"),
    "OverfittingDetector": (".statistics", "OverfittingDetector"),
    "AdversarialValidator": (".statistics", "AdversarialValidator"),
    "AntiOverfitDetector": (".statistics", "AntiOverfitDetector"),
    "FactorCandidate": (".statistics", "FactorCandidate"),
    "CapacityAnalysis": (".statistics", "CapacityAnalysis"),
    "check_parquet_status": (".statistics", "check_parquet_status"),
    "run_audit": (".statistics", "run_audit"),
    "verify_factors_registered": (".statistics", "verify_factors_registered"),
    "BatchAuditResult": (".statistics", "BatchAuditResult"),
    "run_batch_audit": (".statistics", "run_batch_audit"),
    "PITAuditResult": (".statistics", "PITAuditResult"),
    "run_pit_audit": (".statistics", "run_pit_audit"),
    "NeutralizedICResult": (".statistics", "NeutralizedICResult"),
    "compute_neutralized_ic": (".statistics", "compute_neutralized_ic"),
    "OrthogonalityResult": (".statistics", "OrthogonalityResult"),
    "compute_orthogonality": (".statistics", "compute_orthogonality"),
    "compute_orthogonality_single": (".statistics", "compute_orthogonality_single"),
    "run_stability_audit": (".statistics", "run_stability_audit"),
    "FactorCorrelationResult": (".statistics", "FactorCorrelationResult"),
    "effective_number_of_bets": (".statistics", "effective_number_of_bets"),
    "partial_ic": (".statistics", "partial_ic"),
    "run_correlation_report": (".statistics", "run_correlation_report"),
    "compute_factor_returns": (".statistics", "compute_factor_returns"),
    "print_returns_report": (".statistics", "print_returns_report"),
    "ALL_FACTORS": (".statistics", "ALL_FACTORS"),
    "FACTOR_TO_FAMILY": (".statistics", "FACTOR_TO_FAMILY"),
    "FAMILY_MAP": (".statistics", "FAMILY_MAP"),
    "FAMILY_DECAY_SPEED": (".statistics", "FAMILY_DECAY_SPEED"),
    "build_auto_family_map": (".statistics", "build_auto_family_map"),
    "classify_column": (".statistics", "classify_column"),
    "get_factor_family": (".statistics", "get_factor_family"),
    "get_family_factors": (".statistics", "get_family_factors"),
    "merge_family_maps": (".statistics", "merge_family_maps"),
    "validate_family_map": (".statistics", "validate_family_map"),
    "analyze_cap_stratification": (".statistics", "analyze_cap_stratification"),
    "bt_cap_split": (".statistics", "bt_cap_split"),
    "load_market_cap_from_cache": (".statistics", "load_market_cap_from_cache"),
    "estimate_strategy_capacity": (".statistics", "estimate_strategy_capacity"),
    "estimate_trade_capacity_from_factor": (
        ".statistics",
        "estimate_trade_capacity_from_factor",
    ),
    "strategy_concentration_risk": (".statistics", "strategy_concentration_risk"),
    "run_basic_validation": (".statistics", "run_basic_validation"),
    "run_comprehensive_validation": (".statistics", "run_comprehensive_validation"),
    "run_factor_cleaning_verification": (
        ".statistics",
        "run_factor_cleaning_verification",
    ),
    "run_multi_date_comparison": (".statistics", "run_multi_date_comparison"),
    "AdversarialResult": (".statistics", "AdversarialResult"),
    "AdvTestResult": (".statistics", "AdvTestResult"),
    "AlertSeverity": (".statistics", "AlertSeverity"),
    "AntiOverfitStatsResult": (".statistics", "AntiOverfitStatsResult"),
    "AntiOverfitTestResult": (".statistics", "AntiOverfitTestResult"),
    "DataMiningResult": (".statistics", "DataMiningResult"),
    "FDRResult": (".statistics", "FDRResult"),
    "ICType": (".statistics", "ICType"),
    "MonitoringAlert": (".statistics", "MonitoringAlert"),
    "OutOfSampleResult": (".statistics", "OutOfSampleResult"),
    "OverfittingResult": (".statistics", "OverfittingResult"),
    "PerformanceComparison": (".statistics", "PerformanceComparison"),
    "FeatureStability": (".statistics", "FeatureStability"),
    "EconomicRobustness": (".statistics", "EconomicRobustness"),
    "RollingMonitorResult": (".statistics", "RollingMonitorResult"),
    # ── 面板工具（真正实现在 core/panel.py，见 docs/refactor/evaluation_split.md） ──
    "align_panels": ("analysis_v2.core.panel", "align_panels"),
    "build_factor_panel": ("analysis_v2.core.panel", "build_factor_panel"),
    "build_returns_panel": ("analysis_v2.core.panel", "build_returns_panel"),
    "multiindex_to_panel": ("analysis_v2.core.panel", "multiindex_to_panel"),
    "panel_to_multiindex": ("analysis_v2.core.panel", "panel_to_multiindex"),
    # ── IC 核心函数（core.ic_core） ──
    "cross_sectional_ic": ("analysis_v2.core.ic_core", "cross_sectional_ic"),
    "cross_sectional_ic_long": ("analysis_v2.core.ic_core", "cross_sectional_ic_long"),
    "ic_decay": ("analysis_v2.core.ic_core", "ic_decay"),
    "ic_half_life": ("analysis_v2.core.ic_core", "ic_half_life"),
    "ic_ir": ("analysis_v2.core.ic_core", "ic_ir"),
    "ic_mean": ("analysis_v2.core.ic_core", "ic_mean"),
    "ic_positive_ratio": ("analysis_v2.core.ic_core", "ic_positive_ratio"),
    "ic_significance": ("analysis_v2.core.ic_core", "ic_significance"),
    "ic_std": ("analysis_v2.core.ic_core", "ic_std"),
    "ic_summary": ("analysis_v2.core.ic_core", "ic_summary"),
    # ── OOS 证书的次要符号（主符号 OOSCertificate/generate_oos_certificate 在核心 15 项里） ──
    "OOSGateConfig": (".reporting.oos_certificate", "OOSGateConfig"),
    "OOSValidationConfig": (".reporting.oos_certificate", "OOSValidationConfig"),
    # ── 原 _LAZY 字典的全部条目 ──
    "TraceResult": (".statistics.audit.trace", "TraceResult"),
    "trace_snapshot": (".statistics.audit.trace", "trace_snapshot"),
    "fast_ic_eval": (".statistics.fast_batch_evaluator", "fast_ic_eval"),
    "run_factor_pool": (".statistics.fast_batch_evaluator", "run_factor_pool"),
    "CandidatePackage": (".protocol", "CandidatePackage"),
    "CandidatePackageManifest": (".protocol", "CandidatePackageManifest"),
    "CertificatePackage": (".protocol", "CertificatePackage"),
    "PackageIO": (".protocol", "PackageIO"),
    "compute_factor_correlation": (
        ".statistics.factor_correlation",
        "compute_factor_correlation",
    ),
    "compute_factor_orthogonality": (
        ".statistics.factor_correlation",
        "compute_factor_orthogonality",
    ),
    "EventStudyAnalyzer": (".statistics.event_study", "EventStudyAnalyzer"),
    "EventStudyConfig": (".statistics.event_study", "EventStudyConfig"),
    "EventStudyResult": (".statistics.event_study", "EventStudyResult"),
    "QuarterlyFactorRefresh": (
        ".statistics.quarterly_reeval",
        "QuarterlyFactorRefresh",
    ),
    "QuarterlyResult": (".statistics.quarterly_reeval", "QuarterlyResult"),
    "compute_quarterly_refresh": (
        ".statistics.quarterly_reeval",
        "compute_quarterly_refresh",
    ),
    "report": (".statistics.quarterly_reeval", "report"),
}


def resolve(name: str):
    """`evaluation.__getattr__` 的实现委托。未登记的名字抛 AttributeError。"""
    if name not in _COMPAT:
        raise AttributeError(
            f"module 'analysis_v2.evaluation' has no attribute {name!r}"
        )

    mod_path, attr_name = _COMPAT[name]
    canonical = (
        f"analysis_v2.evaluation{mod_path}.{attr_name}"
        if mod_path.startswith(".")
        else f"{mod_path}.{attr_name}"
    )
    warnings.warn(
        f"from analysis_v2.evaluation import {name} 已弃用，请改用 {canonical}",
        DeprecationWarning,
        stacklevel=3,
    )
    mod = importlib.import_module(mod_path, "analysis_v2.evaluation")
    return getattr(mod, attr_name)
