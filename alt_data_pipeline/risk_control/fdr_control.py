"""
FDR校正和数据挖掘控制模块

1. Benjamini-Hochberg FDR
2. 多重检验校正
3. 数据挖掘偏差检测
4. Out-of-Sample保护
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Union, Tuple
import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class CorrectionMethod(Enum):
    BONFERRONI = "bonferroni"
    HOLM = "holm"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"
    BENJAMINI_YEKUTIELI = "benjamini_yekutieli"


@dataclass
class FDRResult:
    """FDR校正结果"""
    original_pvalues: np.ndarray
    corrected_pvalues: np.ndarray
    rejected: np.ndarray
    method: str
    alpha: float
    num_rejected: int


@dataclass
class DataMiningResult:
    """数据挖掘检测结果"""
    overfitting_score: float
    multiple_testing_bias: float
    selection_bias_score: float
    p_hacking_probability: float
    warnings: List[str]


@dataclass
class OutOfSampleResult:
    """Out-of-Sample测试结果"""
    is_significant: bool
    oos_performance: float
    degradation_ratio: float
    stability_score: float


class FDRController:
    """
    FDR校正和数据挖掘控制

    提供多重检验校正、数据挖掘偏差检测和OOS保护。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        return {
            "alpha": 0.05,  # 显著性水平
            "correction_method": "benjamini_hochberg",
            "min_tests": 10,  # 最少检验次数
            "oos_split_ratio": 0.3,  # OOS比例
            "overfitting_threshold": 0.2,  # 过拟合阈值
        }

    def correct_multiple_testing(
        self,
        pvalues: Union[List[float], np.ndarray],
        method: Optional[str] = None
    ) -> FDRResult:
        """
        多重检验校正

        Args:
            pvalues: 原始p值数组
            method: 校正方法

        Returns:
            FDR校正结果
        """
        pvals = np.array(pvalues)
        if len(pvals) < self.config["min_tests"]:
            logger.warning("检验次数过少，可能导致不准确的校正")
            return FDRResult(
                original_pvalues=pvals,
                corrected_pvalues=pvals,
                rejected=pvals < self.config["alpha"],
                method="none",
                alpha=self.config["alpha"],
                num_rejected=np.sum(pvals < self.config["alpha"])
            )

        method = method or self.config["correction_method"]

        if method == "bonferroni":
            corrected, rejected = self._bonferroni_correction(pvals)
        elif method == "holm":
            corrected, rejected = self._holm_correction(pvals)
        elif method == "benjamini_hochberg":
            corrected, rejected = self._benjamini_hochberg_correction(pvals)
        elif method == "benjamini_yekutieli":
            corrected, rejected = self._benjamini_yekutieli_correction(pvals)
        else:
            raise ValueError(f"不支持的校正方法: {method}")

        return FDRResult(
            original_pvalues=pvals,
            corrected_pvalues=corrected,
            rejected=rejected,
            method=method,
            alpha=self.config["alpha"],
            num_rejected=np.sum(rejected)
        )

    def _bonferroni_correction(self, pvalues: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Bonferroni校正"""
        m = len(pvalues)
        corrected = pvalues * m
        corrected = np.clip(corrected, 0, 1)
        rejected = corrected < self.config["alpha"]
        return corrected, rejected

    def _holm_correction(self, pvalues: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Holm校正"""
        m = len(pvalues)
        sorted_indices = np.argsort(pvalues)
        sorted_pvals = pvalues[sorted_indices]

        corrected = np.zeros_like(sorted_pvals)
        rejected = np.zeros(m, dtype=bool)

        for i in range(m):
            corrected[i] = sorted_pvals[i] * (m - i)
            if corrected[i] < self.config["alpha"]:
                rejected[sorted_indices[i]] = True
            else:
                break

        return corrected, rejected

    def _benjamini_hochberg_correction(self, pvalues: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Benjamini-Hochberg FDR校正"""
        return multipletests(pvalues, alpha=self.config["alpha"], method='fdr_bh')[1:3]

    def _benjamini_yekutieli_correction(self, pvalues: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Benjamini-Yekutieli FDR校正"""
        return multipletests(pvalues, alpha=self.config["alpha"], method='fdr_by')[1:3]

    def detect_data_mining(
        self,
        factor_results: List[Dict[str, Any]],
        total_tests: int,
        selection_criteria: Optional[List[str]] = None
    ) -> DataMiningResult:
        """
        检测数据挖掘偏差

        Args:
            factor_results: 因子检验结果列表
            total_tests: 总检验次数
            selection_criteria: 选择标准

        Returns:
            数据挖掘检测结果
        """
        if not factor_results:
            return DataMiningResult(0, 0, 0, 0, [])

        # 过拟合得分：基于结果的极端程度
        pvalues = [r.get('pvalue', 1.0) for r in factor_results]
        overfitting_score = self._calculate_overfitting_score(pvalues)

        # 多重检验偏差：校正前后拒绝比例差异
        multiple_testing_bias = self._calculate_multiple_testing_bias(pvalues)

        # 选择偏差：基于选择标准的偏差
        selection_bias_score = self._calculate_selection_bias(factor_results, selection_criteria)

        # p-hacking概率：基于分布特征
        p_hacking_probability = self._calculate_p_hacking_probability(pvalues, total_tests)

        warnings = []
        if overfitting_score > self.config["overfitting_threshold"]:
            warnings.append(f"过拟合风险高: {overfitting_score:.3f}")
        if multiple_testing_bias > 0.5:
            warnings.append(f"多重检验偏差显著: {multiple_testing_bias:.3f}")
        if selection_bias_score > 0.3:
            warnings.append(f"选择偏差可能存在: {selection_bias_score:.3f}")
        if p_hacking_probability > 0.1:
            warnings.append(f"p-hacking风险: {p_hacking_probability:.3f}")

        return DataMiningResult(
            overfitting_score=overfitting_score,
            multiple_testing_bias=multiple_testing_bias,
            selection_bias_score=selection_bias_score,
            p_hacking_probability=p_hacking_probability,
            warnings=warnings
        )

    def _calculate_overfitting_score(self, pvalues: List[float]) -> float:
        """计算过拟合得分"""
        if not pvalues:
            return 0

        # 过拟合 = 显著结果比例的极端程度
        significant = np.array(pvalues) < self.config["alpha"]
        sig_ratio = np.mean(significant)

        # 期望显著比例
        expected = self.config["alpha"]

        # 偏差程度
        overfitting = abs(sig_ratio - expected) / expected if expected > 0 else 0

        return min(overfitting, 1.0)  # 限制在0-1

    def _calculate_multiple_testing_bias(self, pvalues: List[float]) -> float:
        """计算多重检验偏差"""
        if len(pvalues) < 10:
            return 0

        # 未校正的显著结果比例
        uncorrected_sig = np.mean(np.array(pvalues) < self.config["alpha"])

        # 校正后的显著结果比例
        corrected_result = self.correct_multiple_testing(pvalues)
        corrected_sig = np.mean(corrected_result.rejected)

        # 偏差 = 校正前后差异
        bias = abs(uncorrected_sig - corrected_sig) / max(uncorrected_sig, 0.01)

        return min(bias, 1.0)

    def _calculate_selection_bias(
        self,
        factor_results: List[Dict[str, Any]],
        selection_criteria: Optional[List[str]]
    ) -> float:
        """计算选择偏差"""
        if not selection_criteria or not factor_results:
            return 0

        # 检查是否有针对性选择标准
        bias_indicators = 0

        for criterion in selection_criteria:
            if 'best' in criterion.lower() or 'top' in criterion.lower():
                bias_indicators += 1
            if 'significant' in criterion.lower() or 'p<' in criterion.lower():
                bias_indicators += 1

        return min(bias_indicators / len(selection_criteria), 1.0)

    def _calculate_p_hacking_probability(self, pvalues: List[float], total_tests: int) -> float:
        """计算p-hacking概率"""
        if len(pvalues) < 10 or total_tests < len(pvalues):
            return 0

        # p-hacking特征：过多边界显著结果 (p≈0.05)
        boundary_sig = np.sum((np.array(pvalues) >= 0.04) & (np.array(pvalues) <= 0.06))
        boundary_ratio = boundary_sig / len(pvalues)

        # 相对于总检验次数的异常显著结果
        expected_boundary = 0.02  # 期望边界比例
        p_hacking_prob = max(0, boundary_ratio - expected_boundary) / (1 - expected_boundary)

        return min(p_hacking_prob, 1.0)

    def out_of_sample_test(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        factor_name: str = "factor"
    ) -> OutOfSampleResult:
        """
        Out-of-Sample测试

        Args:
            factor_panel: 因子面板
            returns_panel: 收益面板
            factor_name: 因子名称

        Returns:
            OOS测试结果
        """
        # 数据分割
        split_ratio = self.config["oos_split_ratio"]
        n_periods = len(factor_panel)
        split_point = int(n_periods * (1 - split_ratio))

        is_panel = factor_panel.iloc[:split_point]
        oos_panel = factor_panel.iloc[split_point:]

        is_returns = returns_panel.loc[is_panel.index]
        oos_returns = returns_panel.loc[oos_panel.index]

        # IS性能
        is_ic = self._calculate_ic(is_panel, is_returns)

        # OOS性能
        oos_ic = self._calculate_ic(oos_panel, oos_returns)

        # 性能衰减
        degradation_ratio = (is_ic - oos_ic) / abs(is_ic) if is_ic != 0 else 0

        # 稳定性得分
        stability_score = 1 - abs(degradation_ratio)

        # OOS显著性
        oos_t_stat = oos_ic / (np.std([is_ic, oos_ic]) / np.sqrt(2)) if np.std([is_ic, oos_ic]) > 0 else 0
        is_significant = abs(oos_t_stat) > 2.0  # 95%置信区间

        return OutOfSampleResult(
            is_significant=is_significant,
            oos_performance=oos_ic,
            degradation_ratio=degradation_ratio,
            stability_score=stability_score
        )

    def _calculate_ic(self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> float:
        """计算IC"""
        common_dates = factor_panel.index.intersection(returns_panel.index)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)

        if len(common_dates) == 0:
            return 0

        factor_aligned = factor_panel.loc[common_dates, common_symbols]
        returns_aligned = returns_panel.loc[common_dates, common_symbols]

        ic_values = []
        for date in common_dates:
            f_vals = factor_aligned.loc[date].dropna()
            r_vals = returns_aligned.loc[date].reindex(f_vals.index).dropna()

            if len(f_vals) > 10:
                ic = stats.spearmanr(f_vals, r_vals)[0]
                ic_values.append(ic)

        return np.mean(ic_values) if ic_values else 0</content>
<parameter name="filePath">analysis_v2/risk_control/fdr_control.py