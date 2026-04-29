"""
中性化Pipeline模块

实现级联中性化：
1. NeutralizationPipeline - 级联中性化
2. OLS + Newey-West回归
3. 暴露验证和R²阈值检查
4. 自动报告生成
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Union, Tuple
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class NeutralizationMethod(Enum):
    OLS = "ols"
    NEWEY_WEST = "newey_west"


@dataclass
class NeutralizationStep:
    """中性化步骤配置"""
    name: str
    factors: List[str]  # 要中性化的因子列表
    method: NeutralizationMethod = NeutralizationMethod.OLS
    r_squared_threshold: float = 0.95
    min_observations: int = 60
    newey_west_lags: int = 5


@dataclass
class NeutralizationResult:
    """中性化结果"""
    neutralized_factor: pd.DataFrame
    r_squared: float
    residuals: pd.DataFrame
    coefficients: Dict[str, float]
    intercept: float
    step_name: str
    exposure_check: Dict[str, float]  # 暴露验证结果


class NeutralizationPipeline:
    """
    级联中性化Pipeline

    支持多步骤级联中性化，每个步骤可以选择不同的因子和方法。
    """

    def __init__(self, steps: List[NeutralizationStep]):
        self.steps = steps

    def neutralize(
        self,
        factor_panel: pd.DataFrame,
        risk_factors: Dict[str, pd.DataFrame],
        report_path: Optional[str] = None
    ) -> Tuple[pd.DataFrame, List[NeutralizationResult]]:
        """
        执行级联中性化

        Args:
            factor_panel: 要中性化的因子面板 (date x symbol)
            risk_factors: 风险因子数据字典
            report_path: 报告保存路径

        Returns:
            (neutralized_panel, results_list)
        """
        current_panel = factor_panel.copy()
        results = []

        for step in self.steps:
            logger.info(f"执行中性化步骤: {step.name}")

            result = self._neutralize_step(
                current_panel, risk_factors, step
            )
            results.append(result)

            # 检查R²阈值
            if result.r_squared > step.r_squared_threshold:
                logger.warning(
                    f"步骤 {step.name} R²过高 ({result.r_squared:.3f}), "
                    f"可能过度中性化"
                )

            # 更新面板用于下一级中性化
            current_panel = result.neutralized_factor

        # 生成报告
        if report_path:
            self._generate_report(results, report_path)

        return current_panel, results

    def _neutralize_step(
        self,
        factor_panel: pd.DataFrame,
        risk_factors: Dict[str, pd.DataFrame],
        step: NeutralizationStep
    ) -> NeutralizationResult:
        """执行单个中性化步骤"""
        # 准备设计矩阵
        X = self._build_design_matrix(factor_panel, risk_factors, step.factors)

        if X.empty or len(X) < step.min_observations:
            logger.warning(f"步骤 {step.name} 数据不足")
            return NeutralizationResult(
                neutralized_factor=factor_panel,
                r_squared=0.0,
                residuals=factor_panel,
                coefficients={},
                intercept=0.0,
                step_name=step.name,
                exposure_check={}
            )

        # 执行回归
        if step.method == NeutralizationMethod.OLS:
            result = self._ols_neutralization(factor_panel, X, step)
        elif step.method == NeutralizationMethod.NEWEY_WEST:
            result = self._newey_west_neutralization(factor_panel, X, step)
        else:
            raise ValueError(f"不支持的中性化方法: {step.method}")

        # 暴露验证
        exposure_check = self._check_exposure(result.neutralized_factor, risk_factors, step.factors)

        result.step_name = step.name
        result.exposure_check = exposure_check

        return result

    def _build_design_matrix(
        self,
        factor_panel: pd.DataFrame,
        risk_factors: Dict[str, pd.DataFrame],
        factor_names: List[str]
    ) -> pd.DataFrame:
        """构建设计矩阵"""
        design_matrix = []

        for factor_name in factor_names:
            if factor_name in risk_factors:
                factor_data = risk_factors[factor_name]
                # 对齐到factor_panel的索引
                aligned = factor_data.reindex(
                    index=factor_panel.index,
                    columns=factor_panel.columns
                )
                design_matrix.append(aligned.stack(dropna=False))
            else:
                logger.warning(f"风险因子 {factor_name} 不可用")
                continue

        if not design_matrix:
            return pd.DataFrame()

        # 合并所有因子
        X = pd.concat(design_matrix, axis=1, keys=factor_names)
        X = X.dropna()

        return X

    def _ols_neutralization(
        self,
        factor_panel: pd.DataFrame,
        X: pd.DataFrame,
        step: NeutralizationStep
    ) -> NeutralizationResult:
        """OLS中性化"""
        # 展平因子面板
        y = factor_panel.stack(dropna=False)
        y = y.reindex(X.index).dropna()

        if len(y) < step.min_observations:
            return NeutralizationResult(
                neutralized_factor=factor_panel,
                r_squared=0.0,
                residuals=factor_panel,
                coefficients={},
                intercept=0.0,
                step_name=step.name,
                exposure_check={}
            )

        # 过滤X到y的索引
        X_filtered = X.reindex(y.index)

        # OLS回归
        X_with_const = sm.add_constant(X_filtered)
        model = sm.OLS(y, X_with_const)
        results = model.fit()

        # 计算残差
        residuals = y - results.fittedvalues
        r_squared = results.rsquared

        # 重塑为面板格式
        residuals_panel = residuals.unstack()
        residuals_panel = residuals_panel.reindex(
            index=factor_panel.index,
            columns=factor_panel.columns
        )

        return NeutralizationResult(
            neutralized_factor=residuals_panel,
            r_squared=r_squared,
            residuals=residuals_panel,
            coefficients=dict(results.params[1:]),  # 排除常数项
            intercept=results.params.iloc[0],
            step_name=step.name,
            exposure_check={}
        )

    def _newey_west_neutralization(
        self,
        factor_panel: pd.DataFrame,
        X: pd.DataFrame,
        step: NeutralizationStep
    ) -> NeutralizationResult:
        """Newey-West中性化"""
        # 展平因子面板
        y = factor_panel.stack(dropna=False)
        y = y.reindex(X.index).dropna()

        if len(y) < step.min_observations:
            return NeutralizationResult(
                neutralized_factor=factor_panel,
                r_squared=0.0,
                residuals=factor_panel,
                coefficients={},
                intercept=0.0,
                step_name=step.name,
                exposure_check={}
            )

        # 过滤X到y的索引
        X_filtered = X.reindex(y.index)

        # OLS回归 (Newey-West用于标准误，不是系数)
        X_with_const = sm.add_constant(X_filtered)
        model = sm.OLS(y, X_with_const)
        results = model.fit(cov_type='HAC', cov_kwds={'maxlags': step.newey_west_lags})

        # 计算残差
        residuals = y - results.fittedvalues
        r_squared = results.rsquared

        # 重塑为面板格式
        residuals_panel = residuals.unstack()
        residuals_panel = residuals_panel.reindex(
            index=factor_panel.index,
            columns=factor_panel.columns
        )

        return NeutralizationResult(
            neutralized_factor=residuals_panel,
            r_squared=r_squared,
            residuals=residuals_panel,
            coefficients=dict(results.params[1:]),  # 排除常数项
            intercept=results.params.iloc[0],
            step_name=step.name,
            exposure_check={}
        )

    def _check_exposure(
        self,
        neutralized_panel: pd.DataFrame,
        risk_factors: Dict[str, pd.DataFrame],
        factor_names: List[str]
    ) -> Dict[str, float]:
        """检查中性化后的暴露"""
        exposure_check = {}

        for factor_name in factor_names:
            if factor_name in risk_factors:
                risk_data = risk_factors[factor_name]
                # 对齐数据
                aligned_risk = risk_data.reindex(
                    index=neutralized_panel.index,
                    columns=neutralized_panel.columns
                )

                # 计算相关系数
                stacked_risk = aligned_risk.stack(dropna=False)
                stacked_neutral = neutralized_panel.stack(dropna=False)

                common_index = stacked_risk.index.intersection(stacked_neutral.index)
                if len(common_index) > 30:
                    corr = stacked_risk.loc[common_index].corr(stacked_neutral.loc[common_index])
                    exposure_check[f"{factor_name}_correlation"] = corr
                else:
                    exposure_check[f"{factor_name}_correlation"] = np.nan

        return exposure_check

    def _generate_report(self, results: List[NeutralizationResult], report_path: str):
        """生成中性化报告"""
        report_lines = ["# 中性化Pipeline报告\n"]

        for result in results:
            report_lines.append(f"## 步骤: {result.step_name}")
            report_lines.append(f"- R²: {result.r_squared:.4f}")
            report_lines.append(f"- 截距: {result.intercept:.6f}")
            report_lines.append("- 系数:"            for factor, coef in result.coefficients.items():
                report_lines.append(f"  - {factor}: {coef:.6f}")
            report_lines.append("- 暴露检查:"            for check, value in result.exposure_check.items():
                report_lines.append(f"  - {check}: {value:.6f}")
            report_lines.append("")

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"中性化报告已保存到: {report_path}")


class StyleFactorLibrary:
    """
    常用风格因子计算方法库（仅因子构造，不包含中性化逻辑）。
    作为 Risk Model 的输入，用于 NeutralizationPipeline 的级联中性化。
    """

    @staticmethod
    def momentum(prices: pd.DataFrame, window: int = 252) -> pd.Series:
        """价格动量因子"""
        returns = prices.pct_change()
        momentum_series = returns.rolling(window).mean()
        return momentum_series.stack() if isinstance(momentum_series, pd.DataFrame) else momentum_series

    @staticmethod
    def value(
        market_caps: pd.Series,
        fundamentals: pd.DataFrame,
        value_measure: str = "book_to_market"
    ) -> pd.Series:
        """估值因子 (B/M ratio 等)"""
        if value_measure in fundamentals.columns:
            value_factor = fundamentals[value_measure]
        else:
            value_factor = 1.0 / market_caps
        return value_factor

    @staticmethod
    def quality(
        fundamentals: pd.DataFrame,
        quality_measures: Optional[List[str]] = None
    ) -> pd.Series:
        """质量因子 (ROE/ROA/Profit Margin 等维度的复合)"""
        if quality_measures is None:
            quality_measures = ["roe", "roa", "profit_margin"]

        scores = []
        for measure in quality_measures:
            if measure in fundamentals.columns:
                z = (fundamentals[measure] - fundamentals[measure].mean()) / fundamentals[measure].std()
                scores.append(z)

        if not scores:
            return pd.Series(dtype=float)

        return pd.concat(scores, axis=1).mean(axis=1)

    @staticmethod
    def volatility(returns: pd.DataFrame, window: int = 252) -> pd.Series:
        """波动率因子"""
        vol = returns.rolling(window).std()
        return vol.stack() if isinstance(vol, pd.DataFrame) else vol</content>
<parameter name="filePath">analysis_v2/risk_control/neutralization_pipeline.py