"""
statistics — 因子统计专用类型定义

包含 IC/FDR/DSR/Overfitting/Adversarial/AntiOverfit/Scoring 等统计类型的 dataclass 定义。
由 statistics/__init__.py 统一导出，供 evaluation/__init__.py 透出到 package 顶层。

与 unified_types.py 的边界：
  - unified_types：共享类型（FactorSpec, FactorCertificate, UnifiedConfig, GateResult, GateContext）
  - statistics._types：纯统计类型（ICResult, QualityGateResult, EvaluationResult 等）
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

# ═══════════════════════════════════════════════════════════════
# Enums
# ═══════════════════════════════════════════════════════════════


class ICType(Enum):
    RANK = "rank"
    PEARSON = "pearson"
    PARTIAL = "partial"


class CorrectionMethod(Enum):
    BONFERRONI = "bonferroni"
    HOLM = "holm"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"
    BENJAMINI_YEKUTIELI = "benjamini_yekutieli"


class OverfittingTest(Enum):
    WALK_FORWARD = "walk_forward"
    TIME_SERIES_SPLIT = "time_series_split"
    BOOTSTRAP = "bootstrap"
    ECONOMIC_CYCLE = "economic_cycle"


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


# ═══════════════════════════════════════════════════════════════
# IC / 分组 / 稳定性 / 容量（QualityGate 子结果）
# ═══════════════════════════════════════════════════════════════


@dataclass
class ICResult:
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_positive_ratio: float
    ic_significance: float
    rolling_ic: pd.Series
    ic_decay: float
    t_stat: float = 0.0
    ic_by_period: dict[int, float] = field(default_factory=dict)
    ic_half_life: float = 0.0
    ic_ci_lower: float = 0.0
    ic_ci_upper: float = 0.0
    ic_nw_t_stat: float = 0.0
    ic_nw_p_value: float = 0.0
    monthly_ic: pd.DataFrame | None = None


@dataclass
class GroupReturnResult:
    q1_return: float
    q5_return: float
    spread_return: float
    spread_t_stat: float
    annualized_spread: float
    max_drawdown: float
    q_returns: dict[str, float] = field(default_factory=dict)
    cumulative_returns: pd.Series | None = None
    monotonicity: float = 0.0


@dataclass
class StabilityResult:
    rolling_ic_mean: float
    rolling_ic_std: float
    seasonality_score: float
    turnover_ratio: float
    rolling_ic_ts: pd.Series | None = None
    market_regime_ic: dict[str, float] = field(default_factory=dict)
    distribution_stability: float = 0.0
    adf_pvalue: float = 0.0
    is_stationary: bool = False


@dataclass
class CapacityResult:
    adv_based_capacity: float
    dollar_capacity: float
    position_limit: float
    turnover_capacity: float
    coverage_ratio: float = 0.0
    avg_effective_stocks: float = 0.0
    value_distribution: dict[str, float] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════
# Quality Gate 主结果
# ═══════════════════════════════════════════════════════════════


@dataclass
class QualityGateResult:
    status: str
    ic_analysis: ICResult
    group_analysis: GroupReturnResult
    stability_analysis: StabilityResult
    capacity_analysis: CapacityResult
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# FDR / 多重比较
# ═══════════════════════════════════════════════════════════════


@dataclass
class FDRResult:
    original_pvalues: np.ndarray
    corrected_pvalues: np.ndarray
    rejected: np.ndarray
    method: str
    alpha: float
    num_rejected: int


@dataclass
class DataMiningResult:
    overfitting_score: float
    multiple_testing_bias: float
    selection_bias_score: float
    p_hacking_probability: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class OutOfSampleResult:
    is_significant: bool
    oos_performance: float
    degradation_ratio: float
    stability_score: float


# ═══════════════════════════════════════════════════════════════
# Overfitting
# ═══════════════════════════════════════════════════════════════


@dataclass
class PerformanceComparison:
    is_performance: float
    oos_performance: float
    performance_ratio: float
    degradation: float
    significance: float


@dataclass
class FeatureStability:
    importance_stability: float
    feature_correlation: float
    rank_stability: float
    time_variation: float


@dataclass
class EconomicRobustness:
    expansion_performance: float
    recession_performance: float
    robustness_score: float
    cycle_sensitivity: float


@dataclass
class OverfittingResult:
    is_overfitted: bool
    confidence_level: float
    performance_comparison: PerformanceComparison
    feature_stability: FeatureStability | None = None
    economic_robustness: EconomicRobustness | None = None
    test_results: dict[str, Any] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# 监控 / 注册
# ═══════════════════════════════════════════════════════════════


@dataclass
class MonitoringAlert:
    factor_id: str
    severity: AlertSeverity
    message: str
    metric_name: str
    current_value: float
    threshold_value: float
    timestamp: datetime
    action_required: str


@dataclass
class FactorMetadata:
    factor_id: str
    display_name: str
    data_source: str
    version: str
    created_at: str
    author: str
    construction: dict[str, Any]
    publication_lag_days: int
    effective_from: str
    coverage_universe: str
    validation_results: dict[str, Any]
    status: str
    decay_threshold_ic: float
    review_frequency_days: int
    code_version: str | None = None
    pipeline_run_id: str | None = None
    last_updated: str | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorMetadata:
        return cls(**data)


# ═══════════════════════════════════════════════════════════════
# Adversarial Validation
# ═══════════════════════════════════════════════════════════════


@dataclass
class AdvTestResult:
    name: str
    passed: bool
    details: dict = field(default_factory=dict)


@dataclass
class AdversarialResult:
    score: float
    recommendation: str
    tests: list[AdvTestResult] = field(default_factory=list)
    passed_count: int = 0
    total_count: int = 4

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "recommendation": self.recommendation,
            "tests": [
                {"name": t.name, "passed": t.passed, "details": t.details}
                for t in self.tests
            ],
            "passed_count": self.passed_count,
            "total_count": self.total_count,
        }


# ═══════════════════════════════════════════════════════════════
# Anti-Overfit
# ═══════════════════════════════════════════════════════════════


@dataclass
class AntiOverfitTestResult:
    name: str
    passed: bool
    details: dict = field(default_factory=dict)


@dataclass
class AntiOverfitStatsResult:
    score: float
    recommendation: str
    tests: list[AntiOverfitTestResult] = field(default_factory=list)
    passed_count: int = 0
    total_count: int = 4

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "recommendation": self.recommendation,
            "tests": [
                {"name": t.name, "passed": t.passed, "details": t.details}
                for t in self.tests
            ],
            "passed_count": self.passed_count,
            "total_count": self.total_count,
        }


# ═══════════════════════════════════════════════════════════════
# Scoring / 评分
# ═══════════════════════════════════════════════════════════════


@dataclass
class RollingMonitorResult:
    roll_ic: float = 0.0
    roll_ir: float = 0.0
    roll_t: float = 0.0
    top_std: float = 0.0
    neg_day: float = 0.0
    win_rate: float = 0.0
    net_ir: float = 0.0


@dataclass
class FactorScore:
    factor_name: str
    total_score: float
    grade: str
    dimension_scores: dict[str, float]
    ranking: int = 0


# ═══════════════════════════════════════════════════════════════
# EvaluationResult — 完整评估结果
# ═══════════════════════════════════════════════════════════════


@dataclass
class EvaluationResult:
    factor_name: str
    factor_id: str = ""
    quality_gate: QualityGateResult | None = None
    fdr: FDRResult | None = None
    overfitting: OverfittingResult | None = None
    alerts: list[MonitoringAlert] = field(default_factory=list)
    score: FactorScore | None = None
    rolling_monitor: RollingMonitorResult | None = None
    adversarial: AdversarialResult | None = None
    anti_overfit_stats: AntiOverfitStatsResult | None = None
    error: str | None = None

    def summary(self) -> pd.DataFrame:
        """一行摘要"""
        data: dict[str, str | float] = {"factor_name": self.factor_name}
        if self.quality_gate:
            ic = self.quality_gate.ic_analysis
            grp = self.quality_gate.group_analysis
            stb = self.quality_gate.stability_analysis
            cap = self.quality_gate.capacity_analysis
            data.update(
                {
                    "ic_mean": ic.ic_mean,
                    "ic_ir": ic.ic_ir,
                    "ic_positive_ratio": ic.ic_positive_ratio,
                    "spread_return": grp.spread_return,
                    "annualized_spread": grp.annualized_spread,
                    "monotonicity": grp.monotonicity,
                    "rolling_ic_mean": stb.rolling_ic_mean,
                    "turnover_ratio": stb.turnover_ratio,
                    "coverage_ratio": cap.coverage_ratio,
                    "status": self.quality_gate.status,
                }
            )
        if self.score:
            data["total_score"] = self.score.total_score
            data["grade"] = self.score.grade
        if self.adversarial:
            data["adv_score"] = self.adversarial.score
            data["adv_recommendation"] = self.adversarial.recommendation
        if self.anti_overfit_stats:
            data["ao_score"] = self.anti_overfit_stats.score
            data["ao_recommendation"] = self.anti_overfit_stats.recommendation
        if self.error:
            data["error"] = self.error
        return pd.DataFrame([data])

    def to_dict(self) -> dict[str, Any]:
        def _convert(v):
            if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)):
                return None
            if isinstance(v, Enum):
                return v.value
            if hasattr(v, "isoformat"):
                return str(v)
            return v

        result: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if isinstance(val, (list, tuple)):
                result[f.name] = [_convert(x) for x in val]
            elif isinstance(val, dict):
                result[f.name] = {k: _convert(v) for k, v in val.items()}
            else:
                result[f.name] = _convert(val)
        return result


__all__ = [
    "AdvTestResult",
    "AdversarialResult",
    "AlertSeverity",
    "AntiOverfitStatsResult",
    "AntiOverfitTestResult",
    "CapacityResult",
    "CorrectionMethod",
    "DataMiningResult",
    "EconomicRobustness",
    "EvaluationResult",
    "FDRResult",
    "FactorMetadata",
    "FactorScore",
    "FeatureStability",
    "GroupReturnResult",
    "ICResult",
    "ICType",
    "MonitoringAlert",
    "OutOfSampleResult",
    "OverfittingResult",
    "OverfittingTest",
    "PerformanceComparison",
    "QualityGateResult",
    "RollingMonitorResult",
    "StabilityResult",
]
