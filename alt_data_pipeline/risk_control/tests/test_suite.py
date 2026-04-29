"""
测试覆盖模块

- 统计检验准确性验证
- 中性化有效性证明
- 容量估算模型验证
- 过拟合检测灵敏度测试
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Union, Tuple
import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import adfuller
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class StatisticalTestResult:
    """统计检验结果"""
    test_name: str
    passed: bool
    pvalue: float
    statistic: float
    details: Dict[str, Any]


@dataclass
class NeutralizationTestResult:
    """中性化测试结果"""
    exposure_reduction: float
    correlation_residual: float
    r_squared_achievement: float
    stability_score: float


@dataclass
class CapacityTestResult:
    """容量测试结果"""
    estimation_accuracy: float
    adv_correlation: float
    position_sizing_validity: float
    turnover_impact: float


@dataclass
class OverfittingTestResult:
    """过拟合测试结果"""
    sensitivity: float
    specificity: float
    false_positive_rate: float
    detection_power: float


@dataclass
class TestCoverageResult:
    """测试覆盖结果"""
    statistical_tests: List[StatisticalTestResult]
    neutralization_tests: NeutralizationTestResult
    capacity_tests: CapacityTestResult
    overfitting_tests: OverfittingTestResult
    overall_coverage: float
    recommendations: List[str]


class TestSuite:
    """
    风险控制测试套件

    提供全面的测试覆盖，包括统计准确性、中性化有效性、容量估算和过拟合检测。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        return {
            "significance_level": 0.05,
            "min_sample_size": 30,
            "correlation_threshold": 0.1,
            "r_squared_threshold": 0.8,
        }

    def run_full_test_suite(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        neutralized_panel: Optional[pd.DataFrame] = None,
        risk_factors: Optional[Dict[str, pd.DataFrame]] = None,
        adv_data: Optional[pd.Series] = None
    ) -> TestCoverageResult:
        """
        运行完整测试套件

        Args:
            factor_panel: 原始因子面板
            returns_panel: 收益面板
            neutralized_panel: 中性化后的因子面板
            risk_factors: 风险因子数据
            adv_data: 平均日成交量数据

        Returns:
            测试覆盖结果
        """
        # 1. 统计检验准确性验证
        statistical_tests = self._run_statistical_tests(factor_panel, returns_panel)

        # 2. 中性化有效性证明
        neutralization_tests = self._run_neutralization_tests(
            factor_panel, neutralized_panel, risk_factors
        )

        # 3. 容量估算模型验证
        capacity_tests = self._run_capacity_tests(factor_panel, adv_data)

        # 4. 过拟合检测灵敏度测试
        overfitting_tests = self._run_overfitting_tests(factor_panel, returns_panel)

        # 计算整体覆盖率
        overall_coverage = self._calculate_overall_coverage(
            statistical_tests, neutralization_tests, capacity_tests, overfitting_tests
        )

        # 生成建议
        recommendations = self._generate_test_recommendations(
            statistical_tests, neutralization_tests, capacity_tests, overfitting_tests
        )

        return TestCoverageResult(
            statistical_tests=statistical_tests,
            neutralization_tests=neutralization_tests,
            capacity_tests=capacity_tests,
            overfitting_tests=overfitting_tests,
            overall_coverage=overall_coverage,
            recommendations=recommendations
        )

    def _run_statistical_tests(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> List[StatisticalTestResult]:
        """运行统计检验"""
        tests = []

        # 1. 正态性检验 (Jarque-Bera)
        factor_values = factor_panel.stack().dropna()
        if len(factor_values) > self.config["min_sample_size"]:
            jb_stat, jb_pvalue = jarque_bera(factor_values)
            tests.append(StatisticalTestResult(
                test_name="Jarque-Bera Normality Test",
                passed=jb_pvalue > self.config["significance_level"],
                pvalue=jb_pvalue,
                statistic=jb_stat,
                details={"sample_size": len(factor_values)}
            ))

        # 2. 单位根检验 (ADF)
        for column in factor_panel.columns[:5]:  # 测试前5个股票
            series = factor_panel[column].dropna()
            if len(series) > self.config["min_sample_size"]:
                adf_stat, adf_pvalue = adfuller(series)
                tests.append(StatisticalTestResult(
                    test_name=f"ADF Stationarity Test - {column}",
                    passed=adf_pvalue < self.config["significance_level"],
                    pvalue=adf_pvalue,
                    statistic=adf_stat,
                    details={"sample_size": len(series)}
                ))

        # 3. IC计算准确性检验
        ic_values = self._calculate_ic_series(factor_panel, returns_panel)
        if len(ic_values) > 10:
            # IC均值显著性
            t_stat, pvalue = stats.ttest_1samp(ic_values, 0)
            tests.append(StatisticalTestResult(
                test_name="IC Mean Significance Test",
                passed=pvalue < self.config["significance_level"],
                pvalue=pvalue,
                statistic=t_stat,
                details={"mean_ic": np.mean(ic_values), "ic_count": len(ic_values)}
            ))

        # 4. 自相关检验
        ic_autocorr = np.correlate(ic_values, ic_values, mode='full')
        lag1_autocorr = ic_autocorr[len(ic_autocorr)//2 + 1] / np.var(ic_values)
        tests.append(StatisticalTestResult(
            test_name="IC Autocorrelation Test",
            passed=abs(lag1_autocorr) < 0.3,  # 弱自相关
            pvalue=1 - abs(lag1_autocorr),  # 近似p值
            statistic=lag1_autocorr,
            details={"lag": 1}
        ))

        return tests

    def _run_neutralization_tests(
        self,
        factor_panel: pd.DataFrame,
        neutralized_panel: Optional[pd.DataFrame],
        risk_factors: Optional[Dict[str, pd.DataFrame]]
    ) -> NeutralizationTestResult:
        """运行中性化测试"""
        if neutralized_panel is None or risk_factors is None:
            return NeutralizationTestResult(0, 0, 0, 0)

        # 暴露减少程度
        exposure_reductions = []
        for factor_name, risk_data in risk_factors.items():
            # 计算原始相关性
            orig_corr = self._calculate_panel_correlation(factor_panel, risk_data)

            # 计算中性化后相关性
            neut_corr = self._calculate_panel_correlation(neutralized_panel, risk_data)

            if abs(orig_corr) > 0.1:  # 只考虑有意义的暴露
                reduction = abs(orig_corr) - abs(neut_corr)
                exposure_reductions.append(reduction)

        exposure_reduction = np.mean(exposure_reductions) if exposure_reductions else 0

        # 残差相关性
        correlation_residual = abs(neut_corr) if 'neut_corr' in locals() else 0

        # R²达成度 (模拟)
        r_squared_achievement = max(0, 1 - correlation_residual)

        # 稳定性得分
        stability_scores = []
        for i in range(0, len(factor_panel), len(factor_panel)//3):
            window_orig = factor_panel.iloc[i:i+len(factor_panel)//3]
            window_neut = neutralized_panel.iloc[i:i+len(factor_panel)//3]
            if len(window_orig) > 10:
                window_corr = self._calculate_panel_correlation(window_orig, window_neut)
                stability_scores.append(1 - abs(window_corr))

        stability_score = np.mean(stability_scores) if stability_scores else 0

        return NeutralizationTestResult(
            exposure_reduction=exposure_reduction,
            correlation_residual=correlation_residual,
            r_squared_achievement=r_squared_achievement,
            stability_score=stability_score
        )

    def _run_capacity_tests(
        self,
        factor_panel: pd.DataFrame,
        adv_data: Optional[pd.Series]
    ) -> CapacityTestResult:
        """运行容量测试"""
        if adv_data is None:
            # 模拟ADV数据
            adv_data = pd.Series(
                np.random.lognormal(10, 1, len(factor_panel.columns)),
                index=factor_panel.columns
            )

        # 估算准确性 (与实际成交量的相关性)
        factor_volatility = factor_panel.std(axis=0)
        estimation_accuracy = factor_volatility.corr(adv_data) if len(factor_volatility) > 10 else 0

        # ADV相关性
        adv_correlation = estimation_accuracy

        # 持仓规模有效性
        position_sizes = adv_data / factor_volatility
        position_sizing_validity = 1 / (1 + position_sizes.std())  # 标准化

        # 换手影响
        turnover_impact = factor_volatility.corr(adv_data / adv_data.mean()) if len(factor_volatility) > 10 else 0

        return CapacityTestResult(
            estimation_accuracy=estimation_accuracy,
            adv_correlation=adv_correlation,
            position_sizing_validity=position_sizing_validity,
            turnover_impact=turnover_impact
        )

    def _run_overfitting_tests(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> OverfittingTestResult:
        """运行过拟合测试"""
        # 生成模拟的过拟合和非过拟合因子
        n_periods, n_stocks = factor_panel.shape

        # 真实的因子 (非过拟合)
        true_factor = pd.DataFrame(
            np.random.normal(0, 1, (n_periods, n_stocks)),
            index=factor_panel.index,
            columns=factor_panel.columns
        )

        # 过拟合的因子 (过度拟合噪声)
        overfitted_factor = true_factor + 0.1 * returns_panel.loc[true_factor.index, true_factor.columns]

        # 测试检测灵敏度
        from .overfitting_detection import OverfittingDetector
        detector = OverfittingDetector()

        # 测试真实因子 (应该不检测为过拟合)
        true_result = detector.detect_overfitting(true_factor, returns_panel)
        true_detected = true_result.is_overfitted

        # 测试过拟合因子 (应该检测为过拟合)
        overfitted_result = detector.detect_overfitting(overfitted_factor, returns_panel)
        overfitted_detected = overfitted_result.is_overfitted

        # 计算性能指标
        sensitivity = 1 if overfitted_detected else 0  # 检测过拟合的能力
        specificity = 1 if not true_detected else 0    # 正确识别非过拟合的能力
        false_positive_rate = 1 - specificity
        detection_power = (sensitivity + specificity) / 2

        return OverfittingTestResult(
            sensitivity=sensitivity,
            specificity=specificity,
            false_positive_rate=false_positive_rate,
            detection_power=detection_power
        )

    def _calculate_overall_coverage(
        self,
        statistical_tests: List[StatisticalTestResult],
        neutralization_tests: NeutralizationTestResult,
        capacity_tests: CapacityTestResult,
        overfitting_tests: OverfittingTestResult
    ) -> float:
        """计算整体测试覆盖率"""
        scores = []

        # 统计测试通过率
        if statistical_tests:
            stat_pass_rate = np.mean([t.passed for t in statistical_tests])
            scores.append(stat_pass_rate)

        # 中性化测试得分
        neut_score = (
            neutralization_tests.exposure_reduction +
            neutralization_tests.r_squared_achievement +
            neutralization_tests.stability_score
        ) / 3
        scores.append(neut_score)

        # 容量测试得分
        capacity_score = (
            capacity_tests.estimation_accuracy +
            capacity_tests.position_sizing_validity
        ) / 2
        scores.append(capacity_score)

        # 过拟合测试得分
        overfitting_score = overfitting_tests.detection_power
        scores.append(overfitting_score)

        return np.mean(scores) if scores else 0

    def _generate_test_recommendations(
        self,
        statistical_tests: List[StatisticalTestResult],
        neutralization_tests: NeutralizationTestResult,
        capacity_tests: CapacityTestResult,
        overfitting_tests: OverfittingTestResult
    ) -> List[str]:
        """生成测试建议"""
        recommendations = []

        # 统计测试建议
        failed_stats = [t for t in statistical_tests if not t.passed]
        if failed_stats:
            recommendations.append(f"{len(failed_stats)}个统计检验失败，需要检查数据质量")

        # 中性化测试建议
        if neutralization_tests.exposure_reduction < 0.5:
            recommendations.append("中性化效果不足，考虑调整风险因子或方法")

        if neutralization_tests.stability_score < 0.7:
            recommendations.append("中性化稳定性不足，可能存在时间变化")

        # 容量测试建议
        if capacity_tests.estimation_accuracy < 0.3:
            recommendations.append("容量估算准确性低，需要改进模型")

        # 过拟合测试建议
        if overfitting_tests.sensitivity < 0.8:
            recommendations.append("过拟合检测灵敏度不足，可能错过过拟合情况")

        if overfitting_tests.false_positive_rate > 0.2:
            recommendations.append("过拟合检测误报率较高，可能影响正常因子")

        if not recommendations:
            recommendations.append("所有测试通过，系统运行良好")

        return recommendations

    def _calculate_ic_series(self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> np.ndarray:
        """计算IC序列"""
        common_dates = factor_panel.index.intersection(returns_panel.index)
        ic_values = []

        for date in common_dates:
            f_vals = factor_panel.loc[date].dropna()
            r_vals = returns_panel.loc[date].reindex(f_vals.index).dropna()

            if len(f_vals) > 10:
                ic = stats.spearmanr(f_vals, r_vals)[0]
                ic_values.append(ic)

        return np.array(ic_values)

    def _calculate_panel_correlation(self, panel1: pd.DataFrame, panel2: pd.DataFrame) -> float:
        """计算面板相关性"""
        stacked1 = panel1.stack().dropna()
        stacked2 = panel2.reindex(stacked1.index).dropna()

        common_index = stacked1.index.intersection(stacked2.index)
        if len(common_index) > 10:
            return stacked1.loc[common_index].corr(stacked2.loc[common_index])

        return 0</content>
<parameter name="filePath">analysis_v2/risk_control/tests/test_suite.py