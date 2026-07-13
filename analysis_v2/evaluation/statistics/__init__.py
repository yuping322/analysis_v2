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
from .adversarial import AdversarialValidator
from .anti_overfit import AntiOverfitDetector

# ── 审计 ─────────────────────────────────────────────────────
from .audit import check_parquet_status, run_audit, verify_factors_registered
from .batch_audit import BatchAuditResult, run_batch_audit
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

# ── 因子相关性 / 收益 ────────────────────────────────────────
from .factor_correlation import (
    FactorCorrelationResult,
    effective_number_of_bets,
    partial_ic,
    run_correlation_report,
)

# ── 因子质量 ─────────────────────────────────────────────────
from .factor_quality import (
    run_basic_validation,
    run_comprehensive_validation,
    run_factor_cleaning_verification,
    run_multi_date_comparison,
)
from .factor_returns import compute_factor_returns, print_returns_report

# ── 因子家族 ─────────────────────────────────────────────────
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
from .fdr import FDRController
from .ic_stability import run_stability_audit
from .monitoring import FactorMonitor

# ── IC / 正交 / 稳定性 ───────────────────────────────────────
from .neutralized_ic import NeutralizedICResult, compute_neutralized_ic
from .orthogonality import (
    OrthogonalityResult,
    compute_orthogonality,
    compute_orthogonality_single,
)
from .overfitting import OverfittingDetector
from .pbo import compute_pbo
from .pit_audit import PITAuditResult, run_pit_audit

# ── 统计引擎 ────────────────────────────────────────────────
from .quality_gate import QualityGate, quantize_factor
from .registry import FactorRegistry
from .scoring import FactorScorer, FactorSelector, compute_ic_weight, rank_factors

__all__ = [k for k in dir() if not k.startswith("_")]
