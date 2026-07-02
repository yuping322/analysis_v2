"""
UnifiedEvaluator 统一类型定义

FactorSpec  → 统一输入
FactorCertificate → 统一输出
GateResult  → 单一 Gate 输出
GateContext → Gate 运行时上下文
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pydantic import BaseModel, Field
from typing import TYPE_CHECKING, Any
from analysis_v2.core.eval_config import QualityGateConfig


if TYPE_CHECKING:

    import pandas as pd


# ═══════════════════════════════════════════════════════════════
# 统一输入
# ═══════════════════════════════════════════════════════════════


@dataclass
class FactorSpec:
    """因子的统一输入描述。

    三种形态（三选一）:
    1. expression: 因子表达式字符串, 如 "rank(ts_corr(close, volume, 20))"
    2. panel: 预计算好的因子值 (date × symbol)
    3. strategy_config: 策略模板参数字典
    """

    name: str
    expression: str | None = None
    panel: Any | None = None  # pd.DataFrame, lazy import
    strategy_config: dict[str, Any] | None = None
    universe: str = "csi500"
    direction: int = 1
    horizon: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def resolve(self) -> Any:
        """将 spec 解析为 factor_data (pd.DataFrame, date×symbol)。"""
        import pandas as pd
        if self.panel is not None:
            return self.panel
        if self.expression is not None:
            from analysis_v2.factors.expression.evaluator import evaluate_expression
            from quantgpt.data.provider import DataProvider
            dp = DataProvider()
            df = dp.load_price_data(self.universe, "2018-01-01", "2026-06-11")
            df = dp.load_fundamental_data(df)
            # Resolve merge-suffix conflicts (moneyflow vs factor-cache overlap)
            for _col in ["margin_balance", "margin_buy_amount", "margin_repay_amount"]:
                if _col not in df.columns:
                    for _sfx in ["_y", "_x"]:
                        _c = _col + _sfx
                        if _c in df.columns:
                            df[_col] = df[_c]
                            break
            # Column aliases for expression compatibility
            _COL_ALIASES = {
                "rzye": "margin_balance",
            }
            for alias, target in _COL_ALIASES.items():
                if target in df.columns and alias not in df.columns:
                    df[alias] = df[target]
            # Compute market_cap if missing: close × outstanding shares
            if "market_cap" not in df.columns and "close" in df.columns and "outstanding_share" in df.columns:
                df["market_cap"] = df["close"] * df["outstanding_share"]
            result = evaluate_expression(self.expression, df)
            # Convert Series (flat index) to DataFrame panel (date × symbol)
            if isinstance(result, pd.Series) and "trade_date" in df.columns and "stock_code" in df.columns:
                result = result.copy()
                result.index = pd.MultiIndex.from_arrays(
                    [df["trade_date"], df["stock_code"]], names=["date", "symbol"]
                )
                result = result.unstack("symbol")
            return result
        if self.strategy_config is not None:
            from analysis_v2.factor_batch.batch_engine import compute_factor
            from quantgpt.data.provider import DataProvider
            dp = DataProvider()
            df = dp.load_price_data(self.universe, "2018-01-01", "2026-06-11")
            df = dp.load_fundamental_data(df)
            return compute_factor(self.strategy_config, df)
        msg = "FactorSpec must have one of: expression, panel, strategy_config"
        raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.expression:
            d["expression"] = self.expression
        if self.strategy_config:
            d["strategy_config"] = self.strategy_config
        d["universe"] = self.universe
        d["direction"] = self.direction
        d["horizon"] = self.horizon
        if self.meta:
            d["meta"] = self.meta
        return d


# ═══════════════════════════════════════════════════════════════
# Gate 相关
# ═══════════════════════════════════════════════════════════════


@dataclass
class GateResult:
    """单个 Gate 的评估结果。"""
    gate_name: str
    passed: bool
    score: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


@dataclass
class GateContext:
    """Gate 运行时上下文，由 UnifiedEvaluator 构建并传入每个 Gate。"""
    factor_panel: Any  # pd.DataFrame
    close_data: Any   # pd.DataFrame
    returns_panel: dict[int, Any]  # {period: pd.DataFrame}
    universe: str
    config: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════
# 统一输出证书
# ═══════════════════════════════════════════════════════════════


@dataclass
class FactorCertificate:
    """因子评估统一输出证书。"""
    factor_name: str
    spec: FactorSpec

    # 状态
    status: str = "PENDING"       # PASS / WATCH / FAIL
    grade: str = ""               # A+ / A / A- / ... / D
    score: float = 0.0

    # 核心 IC / 分组分析（来自 QualityGate）
    quality_gate_result: Any = None   # QualityGateResult
    score_result: Any = None          # FactorScore

    # OOS 证书
    oos_certificate: Any = None       # OOSCertificate

    # 各 Gate 结果
    gates: dict[str, GateResult] = field(default_factory=dict)

    # 过拟合 / 对抗 / 稳健性
    overfitting_result: Any = None
    adversarial_result: Any = None
    anti_overfit_result: Any = None

    # 回测
    backtest_result: Any = None       # UnifiedBacktestResult

    # 报告
    report_path: str | None = None

    # 建议 / 警告
    recommendations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


    # 失败原因（status=FAIL 时）
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "factor_name": self.factor_name,
            "status": self.status,
            "grade": self.grade,
            "score": self.score,
            "spec": self.spec.to_dict(),
            "recommendations": self.recommendations,
            "warnings": self.warnings,
            "failure_reasons": self.failure_reasons,
        }
        if self.report_path:
            d["report_path"] = self.report_path
        # Gate 摘要
        d["gates"] = {
            name: {
                "passed": g.passed,
                "score": g.score,
                "warnings": g.warnings,
            }
            for name, g in self.gates.items()
        }
        return d

    def summary(self) -> dict[str, Any]:
        """简要摘要卡片。"""
        gate_summary = {
            name: "✅" if g.passed else "❌"
            for name, g in self.gates.items()
        }
        return {
            "factor": self.factor_name,
            "status": self.status,
            "grade": self.grade,
            "score": self.score,
            "gates": gate_summary,
            "n_warnings": len(self.warnings),
            "n_recommendations": len(self.recommendations),
        }


# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════


class UnifiedConfig(BaseModel):
    """UnifiedEvaluator 运行时配置。"""
    periods: tuple[int, ...] = (1, 5, 10, 20)
    do_backtest: bool = True
    report_dir: str | None = None
    export_json: bool = True
    export_html: bool = True

    # 各 Gate 开关
    enabled_gates: list[str] | None = None  # None = 全部启用

    # QualityGate 配置覆盖
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    # OOS 配置覆盖
    oos_cfg: dict[str, Any] = Field(default_factory=dict)
    # 回测配置覆盖
    backtest_cfg: dict[str, Any] = Field(default_factory=dict)



# ═══════════════════════════════════════════════════════════════
# Legacy types (moved from types.py for single-source-of-truth)
# ═══════════════════════════════════════════════════════════════

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

# ── Enums ──────────────────────────────────────────────────────────────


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


# ── Quality Gate Dataclasses ──────────────────────────────────────────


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


@dataclass
class QualityGateResult:
    status: str
    ic_analysis: ICResult
    group_analysis: GroupReturnResult
    stability_analysis: StabilityResult
    capacity_analysis: CapacityResult
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


# ── FDR Dataclasses ──────────────────────────────────────────────────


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


# ── Overfitting Dataclasses ──────────────────────────────────────────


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


# ── Monitoring Dataclasses ────────────────────────────────────────────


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


# ── Registry Dataclasses ──────────────────────────────────────────────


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


# ── Adversarial Validation Dataclasses ───────────────────────────────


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


# ── Anti-Overfit Dataclasses ─────────────────────────────────────────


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


# ── Scoring Dataclasses ──────────────────────────────────────────────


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


# ── Core Evaluation Result ────────────────────────────────────────────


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
        data: dict[str, str | float] = {
            "factor_name": self.factor_name,
        }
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
        import numpy as np
        import pandas as pd

        def _convert(v):
            if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)):
                return None
            if isinstance(v, Enum):
                return v.value
            if hasattr(v, "isoformat"):
                return str(v)
            return v

        result = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if isinstance(val, (list, tuple)):
                result[f.name] = [_convert(x) for x in val]
            elif isinstance(val, dict):
                result[f.name] = {k: _convert(v) for k, v in val.items()}
            else:
                result[f.name] = _convert(val)
        return result

