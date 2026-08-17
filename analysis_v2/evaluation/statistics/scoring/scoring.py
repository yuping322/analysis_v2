"""
综合评分与因子筛选模块

融入:
- sbt factor_old/factor.py: 动态阈值表
- FactorHub comprehensive_scoring_service.py: 多维度评分 + 等级 + 排名
- sbt model_pipeline.py: EMA-based IC weighted fusion
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics._types import FactorScore, QualityGateResult

logger = logging.getLogger(__name__)

# ── 评分阈值静态定义 ──
# 原从 evaluation.cli.config.ScoringConfig 懒加载，
# 但 statistics/ 不应依赖 cli/。直接定义在此消除跨子包反向依赖。
_SCORING_THRESHOLDS: dict[int, dict[str, float]] = {
    1: {
        "ic": 0.03,
        "ir": 0.8,
        "ret": 0.15,
        "mono": 0.85,
        "turn": 0.60,
        "tau": 8,
        "sharpe": 1.0,
        "net_ir": 0.2,
        "cap": 3,
    },
    5: {
        "ic": 0.05,
        "ir": 1.0,
        "ret": 0.12,
        "mono": 0.85,
        "turn": 0.40,
        "tau": 10,
        "sharpe": 0.8,
        "net_ir": 0.3,
        "cap": 5,
    },
    10: {
        "ic": 0.05,
        "ir": 1.0,
        "ret": 0.10,
        "mono": 0.80,
        "turn": 0.30,
        "tau": 12,
        "sharpe": 0.8,
        "net_ir": 0.3,
        "cap": 5,
    },
    20: {
        "ic": 0.04,
        "ir": 0.8,
        "ret": 0.08,
        "mono": 0.75,
        "turn": 0.25,
        "tau": 15,
        "sharpe": 0.7,
        "net_ir": 0.3,
        "cap": 5,
    },
}


def _ensure_thresholds() -> dict[int, dict[str, float]]:
    return _SCORING_THRESHOLDS


def __getattr__(name: str) -> Any:
    if name == "DYNAMIC_THRESHOLDS":
        return _ensure_thresholds()
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


# IC 维度评分：|IC| -> 0-100 分段线性映射（P2-13 重校）。
# 锚点基于 A 股日频截面因子的现实分布校准：|IC| 0.02（弱可用）->40，
# 0.05（良好）->70，0.08（优秀/罕见）->90，0.10+（顶级）->100。
# 原公式 min(100, |IC|*200) 要求 |IC|>=0.30 才能拿到满分，现实中几乎不可达
# （即使 IR/spread/stability/capacity 全部满分，总分也只能到约75分/B+），
# 导致 A/A+ 等级形同虚设。
_IC_SCORE_BREAKPOINTS = [0.0, 0.02, 0.05, 0.08, 0.10]
_IC_SCORE_VALUES = [0.0, 40.0, 70.0, 90.0, 100.0]


def _ic_dimension_score(ic_mean: float) -> float:
    """|IC mean| 映射到 0-100 分（分段线性插值，超出上界钳位到100）。"""
    return float(np.interp(abs(ic_mean), _IC_SCORE_BREAKPOINTS, _IC_SCORE_VALUES))


DEFAULT_WEIGHTS = {
    "ic": 0.25,
    "ir": 0.25,
    "spread": 0.20,
    "stability": 0.15,
    "capacity": 0.15,
}

GRADE_THRESHOLDS = [
    (95, "A+"),
    (90, "A"),
    (80, "A-"),
    (70, "B+"),
    (60, "B"),
    (50, "B-"),
    (40, "C+"),
    (30, "C"),
    (20, "C-"),
]


def get_grade(score: float) -> str:
    """分数 → 等级 (FactorHub comprehensive_scoring_service)"""
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "D"


class FactorScorer:
    """
    多维度因子综合评分器。

    评分维度:
    - IC (25%): IC mean 映射到 0-100
    - IR (25%): IR 映射到 0-100
    - 分组收益 (20%): 年化多空利差映射
    - 稳定性 (15%): rolling IC std 倒数映射
    - 容量 (15%): coverage_ratio 映射
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        thresholds: dict[int, dict[str, float]] | None = None,
    ):
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.thresholds = thresholds or _ensure_thresholds()

    def score(
        self,
        qg_result: QualityGateResult,
        period: int = 5,
        factor_name: str = "",
    ) -> FactorScore:
        """
        对单个因子质量门结果进行综合评分。

        Args:
            qg_result: 质量门结果
            period: 持有期 (用于选择对应阈值)
            factor_name: 因子名称

        Returns:
            FactorScore: 评分结果
        """
        ic = qg_result.ic_analysis
        grp = qg_result.group_analysis
        stb = qg_result.stability_analysis
        cap = qg_result.capacity_analysis

        wh = self.thresholds.get(period, self.thresholds[5])

        ic_ir_score = (
            min(100, max(0, abs(ic.ic_ir) / wh["ir"] * 100)) if wh["ir"] > 0 else 0
        )
        spread_score = (
            min(100, max(0, abs(grp.annualized_spread) / wh["ret"] * 100))
            if wh["ret"] > 0
            else 0
        )
        stability_score = min(100, max(0, 100 - stb.rolling_ic_std * 200))
        capacity_score = min(100, max(0, cap.coverage_ratio * 100))

        total = (
            self.weights.get("ic", DEFAULT_WEIGHTS["ic"])
            * _ic_dimension_score(ic.ic_mean)
            + self.weights.get("ir", DEFAULT_WEIGHTS["ir"]) * ic_ir_score
            + self.weights.get("spread", DEFAULT_WEIGHTS["spread"]) * spread_score
            + self.weights.get("stability", DEFAULT_WEIGHTS["stability"])
            * stability_score
            + self.weights.get("capacity", DEFAULT_WEIGHTS["capacity"]) * capacity_score
        )

        grade = get_grade(total)

        return FactorScore(
            factor_name=factor_name or "",
            total_score=round(total, 2),
            grade=grade,
            dimension_scores={
                "ic": round(_ic_dimension_score(ic.ic_mean), 2),
                "ir": round(ic_ir_score, 2),
                "spread": round(spread_score, 2),
                "stability": round(stability_score, 2),
                "capacity": round(capacity_score, 2),
            },
        )

    def score_batch(
        self,
        results: dict[str, QualityGateResult],
        period: int = 5,
    ) -> pd.DataFrame:
        """
        批量评分并生成排序表。

        Args:
            results: {factor_name: QualityGateResult}
            period: 持有期

        Returns:
            pd.DataFrame: 排序后的评分表
        """
        scores = []
        for name, r in results.items():
            s = self.score(r, period=period, factor_name=name)
            scores.append(s)

        if not scores:
            return pd.DataFrame(
                columns=[
                    "factor_name",
                    "total_score",
                    "grade",
                    "ic",
                    "ir",
                    "spread",
                    "stability",
                    "capacity",
                ]
            )

        df = pd.DataFrame(
            [
                {
                    "factor_name": s.factor_name,
                    "total_score": s.total_score,
                    "grade": s.grade,
                    **s.dimension_scores,
                }
                for s in scores
            ]
        )
        df = df.sort_values("total_score", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
        df.index.name = "rank"
        return df


class FactorSelector:
    """基于评分筛选因子"""

    @staticmethod
    def select(
        scores_df: pd.DataFrame,
        min_score: float = 60.0,
        max_count: int = 20,
    ) -> list[str]:
        """
        筛选合格因子。

        Args:
            scores_df: score_batch 输出
            min_score: 最低总分
            max_count: 最大数量

        Returns:
            选中的因子名称列表
        """
        filtered = scores_df[scores_df["total_score"] >= min_score]
        return filtered.head(max_count)["factor_name"].tolist()

    @staticmethod
    def rank(
        scores_df: pd.DataFrame,
        by: str = "total_score",
    ) -> pd.DataFrame:
        """
        按指定维度排序。

        Args:
            scores_df: score_batch 输出
            by: 排序维度的列名

        Returns:
            排序后的 DataFrame
        """
        return scores_df.sort_values(by, ascending=False)


def compute_ic_weight(
    daily_ic: pd.Series,
    ema_span: int = 60,
    min_periods: int = 20,
    ic_floor: float = 0.02,
    vol_penalty: float = 5.0,
) -> float:
    """
    EMA-based IC 动态权重 (sbt model_pipeline._compute_weight)。

    权重 = max(EMA(IC) - floor, 0) * 1/(1 + vol_penalty * IC_std)
    """
    if daily_ic.empty:
        return 0.0
    ema = daily_ic.ewm(span=ema_span, min_periods=min_periods).mean().iloc[-1]
    if np.isnan(ema):
        return 0.0
    adj = ema - ic_floor
    if adj <= 0:
        return 0.0
    ic_std = daily_ic.std(ddof=0)
    if np.isnan(ic_std):
        ic_std = 0.0
    stability = 1.0 / (1.0 + vol_penalty * ic_std)
    return max(adj * max(stability, 0.0), 0.0)


def rank_factors(factors_data: dict[str, QualityGateResult]) -> pd.DataFrame:
    """
    快速因因子排名 (便捷函数)。
    """
    scorer = FactorScorer()
    return scorer.score_batch(factors_data)
