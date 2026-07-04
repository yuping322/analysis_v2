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
    ICType, CorrectionMethod, OverfittingTest, AlertSeverity,
    ICResult, GroupReturnResult, StabilityResult, CapacityResult,
    QualityGateResult,
    FDRResult, DataMiningResult, OutOfSampleResult,
    PerformanceComparison, FeatureStability, EconomicRobustness,
    OverfittingResult,
    MonitoringAlert, FactorMetadata,
    AdvTestResult, AdversarialResult,
    AntiOverfitTestResult, AntiOverfitStatsResult,
    RollingMonitorResult, FactorScore,
    EvaluationResult,
)

# ── 统计引擎 ────────────────────────────────────────────────
from .quality_gate import QualityGate, quantize_factor
from .scoring import FactorScorer, FactorSelector, compute_ic_weight, rank_factors
from .monitoring import FactorMonitor
from .registry import FactorRegistry
from .fdr import FDRController
from .overfitting import OverfittingDetector
from .adversarial import AdversarialValidator
from .anti_overfit import AntiOverfitDetector
from .pbo import compute_pbo
from .candidate import FactorCandidate
from .capacity_analysis import CapacityAnalysis, estimate_strategy_capacity, estimate_trade_capacity_from_factor, strategy_concentration_risk

# ── 审计 ─────────────────────────────────────────────────────
from .audit import check_parquet_status, run_audit, verify_factors_registered
from .batch_audit import BatchAuditResult, run_batch_audit
from .pit_audit import PITAuditResult, run_pit_audit

# ── IC / 正交 / 稳定性 ───────────────────────────────────────
from .neutralized_ic import NeutralizedICResult, compute_neutralized_ic
from .orthogonality import OrthogonalityResult, compute_orthogonality, compute_orthogonality_single
from .ic_stability import run_stability_audit

# ── 因子相关性 / 收益 ────────────────────────────────────────
from .factor_correlation import FactorCorrelationResult, effective_number_of_bets, partial_ic, run_correlation_report
from .factor_returns import compute_factor_returns, print_returns_report

# ── 因子家族 ─────────────────────────────────────────────────
from .family_map import (
    ALL_FACTORS, FACTOR_TO_FAMILY, FAMILY_MAP, FAMILY_DECAY_SPEED,
    build_auto_family_map, classify_column, get_factor_family,
    get_family_factors, merge_family_maps, validate_family_map,
)

# ── 商业对比 / 批量 ──────────────────────────────────────────
from .factor_comparison.commercial_compare import (
    compute_batch_factors, get_all_symbols, get_parquet_files,
    run_compute_and_compare,
)

# ── 市值分层 / 容量分析 ──────────────────────────────────────
from .cap_stratification import analyze_cap_stratification, bt_cap_split, load_market_cap_from_cache

# ── 因子质量 ─────────────────────────────────────────────────
from .factor_quality import (
    run_basic_validation, run_comprehensive_validation,
    run_factor_cleaning_verification, run_multi_date_comparison,
)

__all__ = [k for k in dir() if not k.startswith("_")]
