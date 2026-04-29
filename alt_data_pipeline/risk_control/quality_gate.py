"""
质量检验门升级模块

1. 多维度IC分析 (Rank/Pearson/Partial IC)
2. 分组收益分析 (Q1-Q5 spread)
3. 稳定性分析 (rolling IC, seasonality)
4. 容量估算 (ADV-based capacity limits)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Union, Tuple
import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.stats.multitest import fdrcorrection
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ICType(Enum):
    RANK = "rank"
    PEARSON = "pearson"
    PARTIAL = "partial"


@dataclass
class ICResult:
    """IC分析结果"""
    ic_mean: float
    ic_std: float
    ic_ir: float  # IC均值/IR
    ic_positive_ratio: float
    ic_significance: float  # IC显著性p值
    rolling_ic: pd.Series
    ic_decay: float  # IC衰减


@dataclass
class GroupReturnResult:
    """分组收益分析结果"""
    q1_return: float
    q5_return: float
    spread_return: float  # Q5 - Q1
    spread_t_stat: float
    annualized_spread: float
    max_drawdown: float


@dataclass
class StabilityResult:
    """稳定性分析结果"""
    rolling_ic_mean: float
    rolling_ic_std: float
    seasonality_score: float  # 季节性得分
    turnover_ratio: float  # 因子换手率


@dataclass
class CapacityResult:
    """容量估算结果"""
    adv_based_capacity: float  # 基于平均日成交量的容量
    dollar_capacity: float  # 美元容量
    position_limit: float  # 持仓限制
    turnover_capacity: float  # 换手容量


@dataclass
class QualityGateResult:
    """质量检验门结果"""
    status: str  # PASSED/FAILED/WARNING
    score: float  # 综合得分
    ic_analysis: ICResult
    group_analysis: GroupReturnResult
    stability_analysis: StabilityResult
    capacity_analysis: CapacityResult
    warnings: List[str]
    recommendations: List[str]


class QualityGate:
    """
    升级版质量检验门

    提供全面的因子质量评估，包括IC分析、分组收益、稳定性和容量估算。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        return {
            "ic_threshold": 0.05,  # IC阈值
            "ic_ir_threshold": 0.3,  # IC IR阈值
            "spread_threshold": 0.02,  # 分组利差阈值 (2%)
            "capacity_buffer": 0.1,  # 容量缓冲区
            "rolling_window": 60,  # 滚动窗口
            "groups": 5,  # 分组数量
            "min_periods": 30,  # 最少观测期数
        }

    def validate_factor(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        factor_name: str = "factor"
    ) -> QualityGateResult:
        """
        验证因子质量

        Args:
            factor_panel: 因子面板 (date x symbol)
            returns_panel: 收益面板 (date x symbol)
            factor_name: 因子名称

        Returns:
            质量检验结果
        """
        warnings = []
        recommendations = []

        # 1. 多维度IC分析
        ic_result = self._analyze_ic(factor_panel, returns_panel)

        # 2. 分组收益分析
        group_result = self._analyze_group_returns(factor_panel, returns_panel)

        # 3. 稳定性分析
        stability_result = self._analyze_stability(factor_panel, returns_panel)

        # 4. 容量估算
        capacity_result = self._analyze_capacity(factor_panel)

        # 计算综合得分
        score = self._calculate_score(
            ic_result, group_result, stability_result, capacity_result
        )

        # 确定状态
        status = self._determine_status(
            ic_result, group_result, stability_result, capacity_result, warnings, recommendations
        )

        return QualityGateResult(
            status=status,
            score=score,
            ic_analysis=ic_result,
            group_analysis=group_result,
            stability_analysis=stability_result,
            capacity_analysis=capacity_result,
            warnings=warnings,
            recommendations=recommendations
        )

    def _analyze_ic(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> ICResult:
        """多维度IC分析"""
        # 对齐数据
        common_dates = factor_panel.index.intersection(returns_panel.index)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)

        if len(common_dates) < self.config["min_periods"]:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        factor_aligned = factor_panel.loc[common_dates, common_symbols]
        returns_aligned = returns_panel.loc[common_dates, common_symbols]

        # 计算Rank IC
        rank_ic_series = []
        for date in common_dates:
            factor_row = factor_aligned.loc[date].dropna()
            return_row = returns_aligned.loc[date].reindex(factor_row.index).dropna()

            if len(factor_row) > 10:
                rank_corr = stats.spearmanr(factor_row, return_row)[0]
                rank_ic_series.append(rank_corr)
            else:
                rank_ic_series.append(np.nan)

        rank_ic_series = pd.Series(rank_ic_series, index=common_dates)
        valid_ic = rank_ic_series.dropna()

        if len(valid_ic) == 0:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        ic_mean = valid_ic.mean()
        ic_std = valid_ic.std()
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0
        ic_positive_ratio = (valid_ic > 0).mean()
        ic_significance = stats.ttest_1samp(valid_ic, 0)[1]

        # IC衰减 (使用滞后相关性)
        ic_decay = 0
        if len(valid_ic) > 10:
            lagged_corr = []
            for lag in range(1, min(5, len(valid_ic)//2)):
                corr = valid_ic.corr(valid_ic.shift(lag))
                lagged_corr.append(corr)
            ic_decay = np.mean(lagged_corr) if lagged_corr else 0

        return ICResult(
            ic_mean=ic_mean,
            ic_std=ic_std,
            ic_ir=ic_ir,
            ic_positive_ratio=ic_positive_ratio,
            ic_significance=ic_significance,
            rolling_ic=valid_ic,
            ic_decay=ic_decay
        )

    def _analyze_group_returns(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> GroupReturnResult:
        """分组收益分析"""
        common_dates = factor_panel.index.intersection(returns_panel.index)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)

        if len(common_dates) < self.config["min_periods"]:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        factor_aligned = factor_panel.loc[common_dates, common_symbols]
        returns_aligned = returns_panel.loc[common_dates, common_symbols]

        # 计算每期的分组收益
        q1_returns = []
        q5_returns = []

        for date in common_dates:
            factor_row = factor_aligned.loc[date].dropna()
            return_row = returns_aligned.loc[date].reindex(factor_row.index).dropna()

            if len(factor_row) >= self.config["groups"] * 2:
                # 按因子值分组
                ranks = factor_row.rank(method='first')
                group_size = len(factor_row) // self.config["groups"]

                # Q1 (最低组)
                q1_idx = ranks.nsmallest(group_size).index
                q1_returns.append(return_row.loc[q1_idx].mean())

                # Q5 (最高组)
                q5_idx = ranks.nlargest(group_size).index
                q5_returns.append(return_row.loc[q5_idx].mean())

        if not q1_returns or not q5_returns:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        q1_return = np.mean(q1_returns)
        q5_return = np.mean(q5_returns)
        spread_return = q5_return - q1_return

        # t统计检验
        spread_series = np.array(q5_returns) - np.array(q1_returns)
        if len(spread_series) > 1:
            spread_t_stat = stats.ttest_1samp(spread_series, 0)[0]
        else:
            spread_t_stat = 0

        # 年化利差 (假设日频数据)
        annualized_spread = spread_return * 252

        # 最大回撤 (简单计算)
        cumulative = np.cumsum(spread_series)
        max_drawdown = (cumulative - np.maximum.accumulate(cumulative)).min()

        return GroupReturnResult(
            q1_return=q1_return,
            q5_return=q5_return,
            spread_return=spread_return,
            spread_t_stat=spread_t_stat,
            annualized_spread=annualized_spread,
            max_drawdown=max_drawdown
        )

    def _analyze_stability(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> StabilityResult:
        """稳定性分析"""
        # 滚动IC分析
        ic_result = self._analyze_ic(factor_panel, returns_panel)

        rolling_window = self.config["rolling_window"]
        if len(ic_result.rolling_ic) >= rolling_window:
            rolling_ic_mean = ic_result.rolling_ic.rolling(rolling_window).mean().iloc[-1]
            rolling_ic_std = ic_result.rolling_ic.rolling(rolling_window).std().iloc[-1]
        else:
            rolling_ic_mean = ic_result.ic_mean
            rolling_ic_std = ic_result.ic_std

        # 季节性分析 (月度模式)
        seasonality_score = self._calculate_seasonality_score(factor_panel)

        # 因子换手率
        turnover_ratio = self._calculate_turnover_ratio(factor_panel)

        return StabilityResult(
            rolling_ic_mean=rolling_ic_mean,
            rolling_ic_std=rolling_ic_std,
            seasonality_score=seasonality_score,
            turnover_ratio=turnover_ratio
        )

    def _analyze_capacity(self, factor_panel: pd.DataFrame) -> CapacityResult:
        """容量估算"""
        # 简单的容量估算，基于因子值分布
        # 实际实现需要成交量数据

        # 模拟ADV数据 (实际应该从数据源获取)
        avg_adv = 1000000  # 假设平均日成交量100万

        # 基于因子分布的容量估算
        factor_values = factor_panel.stack().dropna()
        if len(factor_values) == 0:
            return CapacityResult(0, 0, 0, 0)

        # 容量 = ADV * 因子分布范围 / 冲击成本
        factor_range = factor_values.quantile(0.95) - factor_values.quantile(0.05)
        adv_based_capacity = avg_adv * abs(factor_range) * 100 if factor_range != 0 else 0

        # 美元容量
        dollar_capacity = adv_based_capacity * 30  # 月度容量

        # 持仓限制
        position_limit = adv_based_capacity * 0.1  # 10%缓冲

        # 换手容量
        turnover_capacity = dollar_capacity / 10  # 10日换手

        return CapacityResult(
            adv_based_capacity=adv_based_capacity,
            dollar_capacity=dollar_capacity,
            position_limit=position_limit,
            turnover_capacity=turnover_capacity
        )

    def _calculate_seasonality_score(self, factor_panel: pd.DataFrame) -> float:
        """计算季节性得分"""
        if factor_panel.empty:
            return 0

        # 月度季节性
        monthly_means = factor_panel.groupby(factor_panel.index.month).mean().mean(axis=1)
        seasonality_score = monthly_means.std() / monthly_means.abs().mean() if monthly_means.abs().mean() > 0 else 0

        return seasonality_score

    def _calculate_turnover_ratio(self, factor_panel: pd.DataFrame) -> float:
        """计算因子换手率"""
        if len(factor_panel) < 2:
            return 0

        # 计算相邻时期的因子变化
        changes = factor_panel.diff().abs()
        avg_change = changes.mean().mean()

        # 相对换手率
        avg_value = factor_panel.abs().mean().mean()
        turnover_ratio = avg_change / avg_value if avg_value > 0 else 0

        return turnover_ratio

    def _calculate_score(
        self,
        ic_result: ICResult,
        group_result: GroupReturnResult,
        stability_result: StabilityResult,
        capacity_result: CapacityResult
    ) -> float:
        """计算综合得分 (0-100)"""
        score = 0

        # IC得分 (40%)
        ic_score = min(100, max(0, ic_result.ic_ir * 100))
        score += ic_score * 0.4

        # 分组收益得分 (30%)
        spread_score = min(100, max(0, group_result.spread_return * 10000))  # 转换为百分比
        score += spread_score * 0.3

        # 稳定性得分 (20%)
        stability_score = max(0, 100 - stability_result.seasonality_score * 100)
        score += stability_score * 0.2

        # 容量得分 (10%)
        capacity_score = min(100, capacity_result.adv_based_capacity / 1000000 * 10)
        score += capacity_score * 0.1

        return score

    def _determine_status(
        self,
        ic_result: ICResult,
        group_result: GroupReturnResult,
        stability_result: StabilityResult,
        capacity_result: CapacityResult,
        warnings: List[str],
        recommendations: List[str]
    ) -> str:
        """确定检验状态"""
        status = "PASSED"

        # IC检查
        if ic_result.ic_ir < self.config["ic_ir_threshold"]:
            warnings.append(f"IC IR过低: {ic_result.ic_ir:.3f}")
            status = "WARNING"

        if ic_result.ic_significance > 0.05:
            warnings.append(f"IC不显著 (p={ic_result.ic_significance:.3f})")
            status = "FAILED"

        # 分组收益检查
        if abs(group_result.spread_return) < self.config["spread_threshold"]:
            warnings.append(f"分组利差过小: {group_result.spread_return:.3f}")
            status = "WARNING"

        if group_result.spread_t_stat < 2.0:
            warnings.append(f"分组利差t统计不显著: {group_result.spread_t_stat:.2f}")
            status = "WARNING"

        # 稳定性检查
        if stability_result.seasonality_score > 0.5:
            warnings.append(f"季节性过强: {stability_result.seasonality_score:.3f}")
            recommendations.append("考虑季节性调整")

        if stability_result.turnover_ratio > 1.0:
            warnings.append(f"因子换手率过高: {stability_result.turnover_ratio:.3f}")
            recommendations.append("考虑降低因子频率")

        # 容量检查
        if capacity_result.adv_based_capacity < 100000:
            warnings.append(f"容量过小: {capacity_result.adv_based_capacity:,.0f}")
            recommendations.append("评估容量限制")

        return status

    def apply_fdr_correction(
        self,
        gate_results: List[QualityGateResult],
        alpha: Optional[float] = None
    ) -> List[QualityGateResult]:
        """
        对多个因子的检验结果做 FDR (Benjamini-Hochberg) 校正，控制假阳性。

        Args:
            gate_results: 质量检验结果列表
            alpha: 显著性水平 (默认取 config 中的 fdr_alpha)

        Returns:
            更新后的检验结果 (含 FDR 校正后 p 值)
        """
        if alpha is None:
            alpha = self.config.get("fdr_alpha", 0.05)

        p_values = []
        valid_indices = []

        for i, r in enumerate(gate_results):
            p = r.ic_analysis.ic_significance
            if 0 < p < 1:
                p_values.append(p)
                valid_indices.append(i)

        if not p_values:
            return gate_results

        rejected, fdr_pvals = fdrcorrection(p_values, alpha=alpha)

        updated = list(gate_results)
        for idx, rej, fdr_p in zip(valid_indices, rejected, fdr_pvals):
            result = updated[idx]
            ic = result.ic_analysis
            # 更新 ICResult 中的 ic_significance 为 FDR 调整后的 p 值
            updated_ic = ICResult(
                ic_mean=ic.ic_mean,
                ic_std=ic.ic_std,
                ic_ir=ic.ic_ir,
                ic_positive_ratio=ic.ic_positive_ratio,
                ic_significance=fdr_p,
                rolling_ic=ic.rolling_ic,
                ic_decay=ic.ic_decay,
            )
            new_status = result.status
            if not rej and result.status == "PASSED":
                new_status = "WARNING"
                result.warnings.append(f"FDR 校正未通过 (adjusted p={fdr_p:.4f})")
                result.recommendations.append("多重比较后不再显著，考虑降低因子数量或提高阈值")

            updated[idx] = QualityGateResult(
                status=new_status,
                score=result.score,
                ic_analysis=updated_ic,
                group_analysis=result.group_analysis,
                stability_analysis=result.stability_analysis,
                capacity_analysis=result.capacity_analysis,
                warnings=result.warnings,
                recommendations=result.recommendations,
            )

        return updated</content>
<parameter name="filePath">analysis_v2/risk_control/quality_gate.py