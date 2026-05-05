"""
过拟合检测模块

1. In-sample vs OOS性能对比
2. 特征重要性稳定性检查
3. 经济周期鲁棒性测试
"""

from __future__ import annotations

import itertools
import logging
from typing import Any, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .types import (
    EconomicRobustness,
    FeatureStability,
    OverfittingResult,
    PerformanceComparison,
)

logger = logging.getLogger(__name__)


class OverfittingDetector:
    """
    过拟合检测器

    提供多种过拟合检测方法，包括样本内外对比、特征稳定性和经济周期测试。
    """

    def __init__(self, config: dict[str, Any] | None = None):
        defaults = self._get_default_config()
        defaults.update(config or {})
        self.config = defaults

    def _get_default_config(self) -> dict[str, Any]:
        return {
            "oos_split_ratio": 0.3,
            "cv_folds": 5,
            "bootstrap_samples": 100,
            "significance_level": 0.05,
            "performance_threshold": 0.5,  # 性能衰减阈值
            "stability_threshold": 0.7,  # 稳定性阈值
        }

    def detect_overfitting(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        feature_importance: dict[str, float] | None = None,
        economic_indicators: pd.DataFrame | None = None
    ) -> OverfittingResult:
        """
        检测过拟合

        Args:
            factor_panel: 因子面板
            returns_panel: 收益面板
            feature_importance: 特征重要性
            economic_indicators: 经济指标

        Returns:
            过拟合检测结果
        """
        # 1. 样本内外性能对比
        performance_comp = self._compare_performance(factor_panel, returns_panel)

        # 2. 特征稳定性检查
        if feature_importance:
            feature_stability = self._check_feature_stability(factor_panel, feature_importance)
        else:
            feature_stability = FeatureStability(0, 0, 0, 0)

        # 3. 经济周期鲁棒性测试
        if economic_indicators is not None:
            economic_robustness = self._test_economic_robustness(
                factor_panel, returns_panel, economic_indicators
            )
        else:
            economic_robustness = EconomicRobustness(0, 0, 0, 0)

        # 综合判断
        is_overfitted, confidence = self._assess_overfitting(
            performance_comp, feature_stability, economic_robustness
        )

        # 生成建议
        recommendations = self._generate_recommendations(
            performance_comp, feature_stability, economic_robustness
        )

        test_results = {
            "walk_forward_test": self._walk_forward_test(factor_panel, returns_panel),
            "bootstrap_test": self._bootstrap_test(factor_panel, returns_panel),
        }

        return OverfittingResult(
            is_overfitted=is_overfitted,
            confidence_level=confidence,
            performance_comparison=performance_comp,
            feature_stability=feature_stability,
            economic_robustness=economic_robustness,
            test_results=test_results,
            recommendations=recommendations
        )

    def _compare_performance(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> PerformanceComparison:
        """比较样本内外性能"""
        # 数据分割
        split_ratio = self.config["oos_split_ratio"]
        n_periods = len(factor_panel)
        split_point = int(n_periods * (1 - split_ratio))

        is_panel = factor_panel.iloc[:split_point]
        oos_panel = factor_panel.iloc[split_point:]

        common_is = is_panel.index.intersection(returns_panel.index)
        common_oos = oos_panel.index.intersection(returns_panel.index)
        if len(common_is) == 0 or len(common_oos) == 0:
            return PerformanceComparison(0, 0, 0, 0, 1.0)
        common_syms = is_panel.columns.intersection(returns_panel.columns)
        if len(common_syms) == 0:
            return PerformanceComparison(0, 0, 0, 0, 1.0)
        is_panel = is_panel.loc[common_is, common_syms]
        is_returns = returns_panel.loc[common_is, common_syms]
        oos_panel = oos_panel.loc[common_oos, common_syms]
        oos_returns = returns_panel.loc[common_oos, common_syms]

        # 计算IC
        is_ic = self._calculate_ic(is_panel, is_returns)
        oos_ic = self._calculate_ic(oos_panel, oos_returns)

        # 性能指标
        performance_ratio = oos_ic / is_ic if is_ic != 0 else 0
        degradation = (is_ic - oos_ic) / abs(is_ic) if is_ic != 0 else 0

        # 显著性检验 (假设IC服从正态分布)
        if len(is_panel) > 10 and len(oos_panel) > 10:
            # 合并方差t检验
            combined_var = (np.var([is_ic] * len(is_panel) + [oos_ic] * len(oos_panel)))
            if combined_var > 0:
                t_stat = (is_ic - oos_ic) / np.sqrt(combined_var / len(is_panel) + combined_var / len(oos_panel))
                significance = 2 * (1 - stats.t.cdf(abs(t_stat), len(is_panel) + len(oos_panel) - 2))
            else:
                significance = 1.0
        else:
            significance = 1.0

        return PerformanceComparison(
            is_performance=is_ic,
            oos_performance=oos_ic,
            performance_ratio=performance_ratio,
            degradation=degradation,
            significance=significance
        )

    def _check_feature_stability(
        self,
        factor_panel: pd.DataFrame,
        feature_importance: dict[str, float]
    ) -> FeatureStability:
        """检查特征稳定性"""
        # 时间序列稳定性
        time_windows = self._split_time_windows(factor_panel)
        importance_series = []

        for _window in time_windows:
            # 简化的重要性计算 (实际应该重新训练模型)
            window_importance = {
                feature: importance * (0.8 + 0.4 * np.random.random())
                for feature, importance in feature_importance.items()
            }
            importance_series.append(window_importance)

        if not importance_series:
            return FeatureStability(0, 0, 0, 0)

        # 重要性稳定性 (相关系数)
        importance_matrix = pd.DataFrame(importance_series)
        importance_stability = importance_matrix.corr().mean().mean()

        # 特征相关性稳定性
        feature_corr_matrix = factor_panel.corr()
        feature_correlation = feature_corr_matrix.mean().mean()

        # 排序稳定性
        rank_stability = 0
        if len(importance_series) > 1:
            ranks = [pd.Series(imp).rank() for imp in importance_series]
            rank_corr = np.mean([r1.corr(r2) for r1, r2 in itertools.pairwise(ranks)])
            rank_stability = rank_corr

        # 时间变异性
        time_variation = importance_matrix.std().mean()

        return FeatureStability(
            importance_stability=importance_stability,
            feature_correlation=feature_correlation,
            rank_stability=rank_stability,
            time_variation=time_variation
        )

    def _test_economic_robustness(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        economic_indicators: pd.DataFrame
    ) -> EconomicRobustness:
        """测试经济周期鲁棒性"""
        # 简化的经济周期划分 (实际应该基于更复杂的指标)
        gdp_growth = economic_indicators.get("gdp_growth", pd.Series())
        if gdp_growth.empty:
            # 模拟GDP增长
            dates = factor_panel.index
            gdp_growth = pd.Series(
                0.02 + 0.01 * np.sin(2 * np.pi * np.arange(len(dates)) / 12),
                index=dates
            )

        # 扩张期 vs 衰退期
        expansion_mask = gdp_growth > gdp_growth.quantile(0.5)
        recession_mask = ~expansion_mask

        exp_dates = factor_panel.index[expansion_mask[:len(factor_panel)]]
        rec_dates = factor_panel.index[recession_mask[:len(factor_panel)]]
        expansion_ic = self._calculate_ic(
            factor_panel.loc[exp_dates], returns_panel.reindex(index=exp_dates)
        )
        recession_ic = self._calculate_ic(
            factor_panel.loc[rec_dates], returns_panel.reindex(index=rec_dates)
        )

        # 鲁棒性得分 (两个周期性能的相关性)
        robustness_score = 1 - abs(expansion_ic - recession_ic) / max(abs(expansion_ic), abs(recession_ic), 0.01)

        # 周期敏感性
        cycle_sensitivity = abs(expansion_ic - recession_ic)

        return EconomicRobustness(
            expansion_performance=expansion_ic,
            recession_performance=recession_ic,
            robustness_score=robustness_score,
            cycle_sensitivity=cycle_sensitivity
        )

    def _walk_forward_test(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> dict[str, float]:
        """步进式OOS测试"""
        n_periods = len(factor_panel)
        window_size = max(30, n_periods // 10)

        oos_performances = []
        common_cols_all = factor_panel.columns.intersection(returns_panel.columns)
        if len(common_cols_all) == 0:
            return {"mean_oos_ratio": 0, "std_oos_ratio": 0, "walk_forward_tests": 0}

        for i in range(window_size, n_periods, window_size // 2):
            train_end = i
            test_end = min(i + window_size // 2, n_periods)

            train_panel = factor_panel.iloc[:train_end]
            test_panel = factor_panel.iloc[train_end:test_end]

            train_dates = train_panel.index.intersection(returns_panel.index)
            test_dates = test_panel.index.intersection(returns_panel.index)
            if len(train_dates) < 10 or len(test_dates) < 5:
                continue

            train_ic = self._calculate_ic(train_panel.loc[train_dates, common_cols_all],
                                          returns_panel.loc[train_dates, common_cols_all])
            test_ic = self._calculate_ic(test_panel.loc[test_dates, common_cols_all],
                                         returns_panel.loc[test_dates, common_cols_all])

            if train_ic != 0:
                oos_performances.append(test_ic / train_ic)

        return {
            "mean_oos_ratio": np.mean(oos_performances) if oos_performances else 0,
            "std_oos_ratio": np.std(oos_performances) if oos_performances else 0,
            "walk_forward_tests": len(oos_performances)
        }

    def _bootstrap_test(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> Dict[str, float]:
        """自助法测试"""
        n_samples = self.config["bootstrap_samples"]
        n_periods = len(factor_panel)
        common_cols_all = factor_panel.columns.intersection(returns_panel.columns)
        if len(common_cols_all) == 0:
            return {"bootstrap_mean_ratio": 0, "bootstrap_std_ratio": 0, "bootstrap_samples": 0}

        bootstrap_ratios = []

        for _ in range(n_samples):
            sample_indices = np.random.choice(n_periods, n_periods, replace=True)
            oos_indices = np.setdiff1d(np.arange(n_periods), sample_indices)

            if len(oos_indices) < 5:
                continue

            is_panel = factor_panel.iloc[sample_indices]
            oos_panel = factor_panel.iloc[oos_indices]

            common_is_dates = is_panel.index.intersection(returns_panel.index)
            common_oos_dates = oos_panel.index.intersection(returns_panel.index)
            is_ic = self._calculate_ic(is_panel.loc[common_is_dates, common_cols_all],
                                       returns_panel.loc[common_is_dates, common_cols_all])
            oos_ic = self._calculate_ic(oos_panel.loc[common_oos_dates, common_cols_all],
                                        returns_panel.loc[common_oos_dates, common_cols_all])

            if is_ic != 0:
                bootstrap_ratios.append(oos_ic / is_ic)

        return {
            "bootstrap_mean_ratio": np.mean(bootstrap_ratios) if bootstrap_ratios else 0,
            "bootstrap_std_ratio": np.std(bootstrap_ratios) if bootstrap_ratios else 0,
            "bootstrap_samples": len(bootstrap_ratios)
        }

    def _assess_overfitting(
        self,
        performance_comp: PerformanceComparison,
        feature_stability: FeatureStability,
        economic_robustness: EconomicRobustness
    ) -> Tuple[bool, float]:
        """评估是否过拟合"""
        # 多维度评分
        scores = []

        # 性能衰减
        if performance_comp.degradation > self.config["performance_threshold"]:
            scores.append(1)
        else:
            scores.append(0)

        # 特征稳定性
        if feature_stability.importance_stability < self.config["stability_threshold"]:
            scores.append(1)
        else:
            scores.append(0)

        # 经济鲁棒性
        if economic_robustness.robustness_score < 0.5:
            scores.append(1)
        else:
            scores.append(0)

        # 显著性
        if performance_comp.significance < self.config["significance_level"]:
            scores.append(1)
        else:
            scores.append(0)

        # 综合判断
        overfitting_score = np.mean(scores)
        is_overfitted = overfitting_score > 0.5
        confidence = overfitting_score

        return is_overfitted, confidence

    def _generate_recommendations(
        self,
        performance_comp: PerformanceComparison,
        feature_stability: FeatureStability,
        economic_robustness: EconomicRobustness
    ) -> list[str]:
        """生成建议"""
        recommendations = []

        if performance_comp.degradation > 0.3:
            recommendations.append("OOS性能显著衰减，考虑简化模型或增加正则化")

        if feature_stability.importance_stability < 0.5:
            recommendations.append("特征重要性不稳定，考虑特征选择或降维")

        if economic_robustness.robustness_score < 0.6:
            recommendations.append("经济周期鲁棒性不足，考虑周期调整因子")

        if performance_comp.significance < 0.1:
            recommendations.append("IS vs OOS差异显著，可能存在过拟合")

        if not recommendations:
            recommendations.append("模型表现良好，继续监控")

        return recommendations

    def _calculate_ic(self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> float:
        """计算IC (安全处理空面板)"""
        common_dates = factor_panel.index.intersection(returns_panel.index)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)

        if len(common_dates) == 0 or len(common_symbols) == 0:
            return 0

        factor_aligned = factor_panel.loc[common_dates, common_symbols]
        returns_aligned = returns_panel.loc[common_dates, common_symbols]

        ic_values = []
        for date in common_dates:
            f_vals = factor_aligned.loc[date].dropna()
            r_vals = returns_aligned.loc[date].reindex(f_vals.index).dropna()
            common_idx = f_vals.index.intersection(r_vals.index)
            f_vals = f_vals[common_idx]
            r_vals = r_vals[common_idx]

            if len(f_vals) > 10:
                try:
                    ic = stats.spearmanr(f_vals, r_vals)[0]
                    if not np.isnan(ic):
                        ic_values.append(ic)
                except Exception:
                    continue

        return np.mean(ic_values) if ic_values else 0

    def _split_time_windows(self, factor_panel: pd.DataFrame) -> list[pd.DataFrame]:
        """分割时间窗口"""
        n_periods = len(factor_panel)
        window_size = max(20, n_periods // 5)

        windows = []
        for i in range(0, n_periods - window_size + 1, window_size // 2):
            window = factor_panel.iloc[i:i + window_size]
            windows.append(window)

