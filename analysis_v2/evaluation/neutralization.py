"""
中性化Pipeline模块

实现级联中性化：
1. NeutralizationPipeline - 级联中性化
2. OLS + Newey-West回归
3. 暴露验证和R²阈值检查
4. 自动报告生成
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


class NeutralizationMethod(Enum):
    OLS = "ols"
    NEWEY_WEST = "newey_west"


@dataclass
class NeutralizationStep:
    """中性化步骤配置"""

    name: str
    factors: list[str]  # 要中性化的因子列表
    method: NeutralizationMethod = NeutralizationMethod.OLS
    r_squared_threshold: float = 0.95
    min_observations: int = 60
    newey_west_lags: int = 5


@dataclass
class NeutralizationResult:
    """中性化结果"""

    neutralized_factor: pd.DataFrame
    avg_r_squared: float
    residuals: pd.DataFrame
    coefficients: dict[str, float]
    intercept: float
    step_name: str
    exposure_check: dict[str, float]  # 暴露验证结果
    date_count: int = 0


class NeutralizationPipeline:
    """
    级联中性化Pipeline

    支持多步骤级联中性化，每个步骤可以选择不同的因子和方法。
    """

    def __init__(self, steps: list[NeutralizationStep]):
        self.steps = steps

    def neutralize(
        self,
        factor_panel: pd.DataFrame,
        risk_factors: dict[str, pd.DataFrame],
        report_path: str | None = None,
    ) -> tuple[pd.DataFrame, list[NeutralizationResult]]:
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

            result = self._neutralize_step(current_panel, risk_factors, step)
            results.append(result)

            # 检查R²阈值
            if result.avg_r_squared > step.r_squared_threshold:
                logger.warning(
                    f"步骤 {step.name} R²过高 ({result.avg_r_squared:.3f}),"
                    " 可能过度中性化"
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
        risk_factors: dict[str, pd.DataFrame],
        step: NeutralizationStep,
    ) -> NeutralizationResult:
        """执行单个中性化步骤"""
        # 准备设计矩阵
        risk_factor_panels = self._build_design_matrix(
            factor_panel, risk_factors, step.factors
        )

        if not risk_factor_panels:
            logger.warning(f"步骤 {step.name} 数据不足")
            return NeutralizationResult(
                neutralized_factor=factor_panel,
                avg_r_squared=0.0,
                residuals=factor_panel,
                coefficients={},
                intercept=0.0,
                step_name=step.name,
                exposure_check={},
            )

        result = self._cross_sectional_neutralize(
            factor_panel, risk_factor_panels, step.factors, step
        )

        # 暴露验证
        exposure_check = self._check_exposure(
            result.neutralized_factor, risk_factors, step.factors
        )

        result.step_name = step.name
        result.exposure_check = exposure_check

        return result

    def _build_design_matrix(
        self,
        factor_panel: pd.DataFrame,
        risk_factors: dict[str, pd.DataFrame],
        factor_names: list[str],
    ) -> list[pd.DataFrame]:
        """构建设计矩阵，返回风险因子面板列表"""
        panels = []

        for factor_name in factor_names:
            if factor_name in risk_factors:
                factor_data = risk_factors[factor_name]
                # 对齐到factor_panel的索引和列
                aligned = factor_data.reindex(
                    index=factor_panel.index, columns=factor_panel.columns
                )
                panels.append(aligned)
            else:
                logger.warning(f"风险因子 {factor_name} 不可用")

        return panels

    def _cross_sectional_neutralize(
        self,
        factor_panel: pd.DataFrame,
        risk_factor_panels: list[pd.DataFrame],
        factor_names: list[str],
        step: NeutralizationStep,
    ) -> NeutralizationResult:
        """逐日截面回归中性化 (Fama-MacBeth风格)"""
        factor_names_list = list(factor_names)

        residuals_dict: dict[pd.Timestamp, pd.Series] = {}
        coefs_list: list[pd.Series] = []
        intercepts_list: list[float] = []
        r2_list: list[float] = []

        for date in factor_panel.index:
            y_t = factor_panel.loc[date].dropna()

            x_parts = {}
            for i, name in enumerate(factor_names_list):
                panel = risk_factor_panels[i]
                if date in panel.index:
                    x_parts[name] = panel.loc[date]

            if not x_parts:
                continue

            x_t = pd.DataFrame(x_parts)

            common_idx = y_t.index.intersection(x_t.dropna().index)
            if len(common_idx) < step.min_observations:
                continue

            y_t_aligned = y_t.loc[common_idx]
            x_t_aligned = x_t.loc[common_idx]

            x_with_const = sm.add_constant(x_t_aligned.astype(float))
            model = sm.OLS(y_t_aligned, x_with_const)
            results = model.fit()

            residuals_t = y_t_aligned - results.fittedvalues
            residuals_dict[date] = residuals_t

            coefs_list.append(results.params[1:])
            intercepts_list.append(float(results.params.iloc[0]))
            r2_list.append(float(results.rsquared))

        if not residuals_dict:
            return NeutralizationResult(
                neutralized_factor=factor_panel,
                avg_r_squared=0.0,
                residuals=factor_panel,
                coefficients={},
                intercept=0.0,
                step_name=step.name,
                exposure_check={},
                date_count=0,
            )

        residuals_panel = pd.DataFrame(residuals_dict).T
        residuals_panel = residuals_panel.reindex(
            index=factor_panel.index, columns=factor_panel.columns
        )

        avg_r_squared = float(np.mean(r2_list))
        all_coefs = pd.concat(coefs_list, axis=1)
        avg_coefficients = dict(all_coefs.mean(axis=1))
        avg_intercept = float(np.mean(intercepts_list))

        return NeutralizationResult(
            neutralized_factor=residuals_panel,
            avg_r_squared=avg_r_squared,
            residuals=residuals_panel,
            coefficients=avg_coefficients,
            intercept=avg_intercept,
            step_name=step.name,
            exposure_check={},
            date_count=len(residuals_dict),
        )

    def _check_exposure(
        self,
        neutralized_panel: pd.DataFrame,
        risk_factors: dict[str, pd.DataFrame],
        factor_names: list[str],
    ) -> dict[str, float]:
        """检查中性化后的暴露（逐日计算相关系数再平均）"""
        exposure_check = {}

        for factor_name in factor_names:
            if factor_name in risk_factors:
                risk_data = risk_factors[factor_name]
                aligned_risk = risk_data.reindex(
                    index=neutralized_panel.index, columns=neutralized_panel.columns
                )

                corr_list = []
                for date in neutralized_panel.index:
                    if date in aligned_risk.index:
                        y = neutralized_panel.loc[date].dropna()
                        x = aligned_risk.loc[date].reindex(y.index).dropna()
                        if len(x) > 30:
                            corr_list.append(x.corr(y))

                if corr_list:
                    exposure_check[f"{factor_name}_correlation"] = float(
                        np.mean(corr_list)
                    )
                else:
                    exposure_check[f"{factor_name}_correlation"] = np.nan

        return exposure_check

    def _generate_report(self, results: list[NeutralizationResult], report_path: str):
        """生成中性化报告"""
        report_lines = ["# 中性化Pipeline报告\n"]

        for result in results:
            report_lines.append(f"## 步骤: {result.step_name}")
            report_lines.append(f"- R²: {result.avg_r_squared:.4f}")
            report_lines.append(f"- 截距: {result.intercept:.6f}")
            report_lines.append("- 系数:")
            for factor, coef in result.coefficients.items():
                report_lines.append(f"  - {factor}: {coef:.6f}")
            report_lines.append("- 暴露检查:")
            for check, value in result.exposure_check.items():
                report_lines.append(f"  - {check}: {value:.6f}")
            report_lines.append("")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))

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
        if isinstance(momentum_series, pd.DataFrame):
            return momentum_series.stack()
        return momentum_series

    @staticmethod
    def value(
        market_caps: pd.Series,
        fundamentals: pd.DataFrame,
        value_measure: str = "book_to_market",
    ) -> pd.Series:
        """估值因子 (B/M ratio 等)"""
        if value_measure in fundamentals.columns:
            value_factor = fundamentals[value_measure]
        else:
            value_factor = 1.0 / market_caps
        return value_factor

    @staticmethod
    def quality(
        fundamentals: pd.DataFrame, quality_measures: list[str] | None = None
    ) -> pd.Series:
        """质量因子 (ROE/ROA/Profit Margin 等维度的复合)"""
        if quality_measures is None:
            quality_measures = ["roe", "roa", "profit_margin"]

        scores = []
        for measure in quality_measures:
            if measure in fundamentals.columns:
                z = (
                    fundamentals[measure] - fundamentals[measure].mean()
                ) / fundamentals[measure].std()
                scores.append(z)

        if not scores:
            return pd.Series(dtype=float)

        return pd.concat(scores, axis=1).mean(axis=1)

    @staticmethod
    def volatility(returns: pd.DataFrame, window: int = 252) -> pd.Series:
        """波动率因子"""
        vol = returns.rolling(window).std()
        if isinstance(vol, pd.DataFrame):
            return vol.stack()
        return vol
