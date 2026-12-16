"""
statistics — 纯因子统计与分析（Layer 1）

只依赖 core、data、factors、indicators。
不能 import backtesting / evaluation.reporting。

这是 statistics 子包的公开 API 入口，所有统计相关的类、函数和类型
都由这里统一导出，供 evaluation/__init__.py 及外部代码导入。
"""

from __future__ import annotations

# ── 类型（来自 _types.py） ──────────────────────────────────
from ._types import (
    AdversarialResult,
    AdvTestResult,
    AlertSeverity,
    AntiOverfitStatsResult,
    AntiOverfitTestResult,
    CapacityResult,
    CorrectionMethod,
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
    OverfittingTest,
    PerformanceComparison,
    QualityGateResult,
    RollingMonitorResult,
    StabilityResult,
)

# ── 审计（见 audit/ 子包） ─────────────────────────────────────
from .audit import (
    BatchAuditResult,
    LookaheadAuditResult,
    PITAuditResult,
    check_parquet_status,
    run_audit,
    run_batch_audit,
    run_lookahead_audit,
    run_pit_audit,
    verify_factors_registered,
)
from .candidate import FactorCandidate

# ── 市值分层 / 容量分析 ──────────────────────────────────────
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

# ── 统一门面 ────────────────────────────────────────────────
from .facade import FactorEval
from .factor_evaluation_bridge import (
    align_wide_panels,
    evaluate_factor_batch,
    evaluate_factor_panel,
    is_factor_evaluation_available,
    run_canonical_portfolios,
    shadow_compare_with_legacy,
)

# ── 因子质量 ─────────────────────────────────────────────────
from .factor_quality import (
    run_basic_validation,
    run_comprehensive_validation,
    run_factor_cleaning_verification,
    run_multi_date_comparison,
)

# ── IC / 相关性 / 正交性（见 ic/ 子包） ───────────────────────
from .ic import (
    FactorCorrelationResult,
    NeutralizedICResult,
    OrthogonalityResult,
    compute_factor_returns,
    compute_neutralized_ic,
    compute_orthogonality,
    compute_orthogonality_single,
    compute_rank_ic,
    dedup_by_correlation,
    effective_number_of_bets,
    partial_ic,
    print_returns_report,
    run_correlation_report,
    run_stability_audit,
)
from .monitoring import FactorMonitor

# ── 统计引擎 ────────────────────────────────────────────────
from .quality_gate import QualityGate, quantize_factor
from .registry import FactorRegistry

# ── 稳健性（见 robustness/ 子包） ─────────────────────────────
from .robustness import (
    AdversarialValidator,
    AntiOverfitDetector,
    OverfittingDetector,
    compute_pbo,
)

# ── 打分 / 归类（见 scoring/ 子包） ────────────────────────────
from .scoring import (
    ALL_FACTORS,
    FACTOR_TO_FAMILY,
    FAMILY_DECAY_SPEED,
    FAMILY_MAP,
    FactorScorer,
    FactorSelector,
    build_auto_family_map,
    classify_column,
    compute_ic_weight,
    get_factor_family,
    get_family_factors,
    merge_family_maps,
    rank_factors,
    validate_family_map,
)

# ── 显著性（见 significance/ 子包） ───────────────────────────
from .significance import FDRController

__all__ = [k for k in dir() if not k.startswith("_")]
