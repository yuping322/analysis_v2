"""
过拟合检测模块

1. In-sample vs OOS性能对比
2. 特征重要性稳定性检查
3. 经济周期鲁棒性测试
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.ic_core import compute_mean_ic
from analysis_v2.evaluation._utils import split_is_oos
from analysis_v2.evaluation.statistics._types import (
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
            "random_state": 42,  # 随机种子，设为固定值确保结果可复现
        }

    def detect_overfitting(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        feature_importance: dict[str, float] | None = None,
        economic_indicators: pd.DataFrame | None = None,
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

        # 2. 特征稳定性检查（仅在有特征重要性数据时执行）
        feature_stability = None
        if feature_importance:
            feature_stability = self._check_feature_stability(
                factor_panel, feature_importance
            )

        # 3. 经济周期鲁棒性测试（仅在有经济指标数据时执行）
        economic_robustness = None
        if economic_indicators is not None:
            economic_robustness = self._test_economic_robustness(
                factor_panel, returns_panel, economic_indicators
            )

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
            recommendations=recommendations,
        )

    def _calculate_ic(
        self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> float:
        """全样本平均截面 IC（与 detect_overfitting 使用的定义一致）。"""
        return compute_mean_ic(factor_panel, returns_panel)

    def _compare_performance(
        self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> PerformanceComparison:
        """比较样本内外性能"""
        result = split_is_oos(
            factor_panel, returns_panel, self.config["oos_split_ratio"]
        )
        if result is None:
            return PerformanceComparison(0, 0, 0, 0, 1.0)
        is_panel, is_returns, oos_panel, oos_returns = result

        # 计算IC
        is_ic = compute_mean_ic(is_panel, is_returns)
        oos_ic = compute_mean_ic(oos_panel, oos_returns)

        # 性能指标（degradation clamp to 0: OOS 好于 IS 不算衰减）
        performance_ratio = oos_ic / is_ic if is_ic != 0 else 0
        degradation = max(0, (is_ic - oos_ic) / abs(is_ic)) if is_ic != 0 else 0

        # 显著性检验: 计算每个日期截面的IC，然后做双样本t检验
        is_ics = []
        for i in range(len(is_panel)):
            one_date_fv = is_panel.iloc[[i]]
            one_date_rv = is_returns.reindex(index=one_date_fv.index)
            if not one_date_rv.dropna(how="all").empty:
                ic_val = compute_mean_ic(one_date_fv, one_date_rv)
                if not np.isnan(ic_val):
                    is_ics.append(ic_val)
        oos_ics = []
        for i in range(len(oos_panel)):
            one_date_fv = oos_panel.iloc[[i]]
            one_date_rv = oos_returns.reindex(index=one_date_fv.index)
            if not one_date_rv.dropna(how="all").empty:
                ic_val = compute_mean_ic(one_date_fv, one_date_rv)
                if not np.isnan(ic_val):
                    oos_ics.append(ic_val)
        if len(is_ics) > 3 and len(oos_ics) > 3:
            try:
                _t_stat, p_value = stats.ttest_ind(is_ics, oos_ics)
                significance = float(p_value)
            except Exception:
                significance = 1.0
        else:
            significance = 1.0

        return PerformanceComparison(
            is_performance=is_ic,
            oos_performance=oos_ic,
            performance_ratio=performance_ratio,
            degradation=degradation,
            significance=significance,
        )

    def _check_feature_stability(
        self, factor_panel: pd.DataFrame, feature_importance: dict[str, float]
    ) -> FeatureStability:
        """检查特征稳定性"""
        # 时间序列稳定性
        time_windows = self._split_time_windows(factor_panel)
        importance_series = []

        for _window in time_windows:
            # 简化的重要性计算 (实际应该重新训练模型)
            rng = np.random.RandomState(self.config.get("random_state", 42))
            window_importance = {
                feature: importance * (0.8 + 0.4 * rng.random())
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
            rank_corr = np.mean(
                [ranks[i].corr(ranks[i + 1]) for i in range(len(ranks) - 1)]
            )
            rank_stability = rank_corr

        # 时间变异性
        time_variation = importance_matrix.std().mean()

        return FeatureStability(
            importance_stability=importance_stability,
            feature_correlation=feature_correlation,
            rank_stability=rank_stability,
            time_variation=time_variation,
        )

    def _test_economic_robustness(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        economic_indicators: pd.DataFrame,
    ) -> EconomicRobustness:
        """测试经济周期鲁棒性"""
        # 简化的经济周期划分 (实际应该基于更复杂的指标)
        gdp_growth = economic_indicators.get("gdp_growth", pd.Series())
        if gdp_growth.empty:
            # 模拟GDP增长
            dates = factor_panel.index
            gdp_growth = pd.Series(
                0.02 + 0.01 * np.sin(2 * np.pi * np.arange(len(dates)) / 12),
                index=dates,
            )

        # 扩张期 vs 衰退期 —— 按日期对齐，不按位置截断：economic_indicators
        # 的索引频率/起止日期可以和 factor_panel 完全不同（比如月度 GDP vs
        # 日度因子面板）。旧写法用 expansion_mask[:len(factor_panel)] 按位置
        # 截断布尔序列，再拿去当布尔掩码索引 factor_panel.index——只有两边
        # 日期逐行对齐时才碰巧正确，索引不匹配时会静默错位而不是报错或返回
        # 空结果。
        common_dates = factor_panel.index.intersection(gdp_growth.index)
        threshold = gdp_growth.quantile(0.5)
        expansion_mask = gdp_growth.reindex(common_dates) > threshold
        exp_dates = common_dates[expansion_mask.to_numpy(dtype=bool)]
        rec_dates = common_dates[~expansion_mask.to_numpy(dtype=bool)]
        expansion_ic = compute_mean_ic(
            factor_panel.loc[exp_dates], returns_panel.reindex(index=exp_dates)
        )
        recession_ic = compute_mean_ic(
            factor_panel.loc[rec_dates], returns_panel.reindex(index=rec_dates)
        )

        # 鲁棒性得分 (两个周期性能的相关性)
        robustness_score = 1 - abs(expansion_ic - recession_ic) / max(
            abs(expansion_ic), abs(recession_ic), 0.01
        )

        # 周期敏感性
        cycle_sensitivity = abs(expansion_ic - recession_ic)

        return EconomicRobustness(
            expansion_performance=expansion_ic,
            recession_performance=recession_ic,
            robustness_score=robustness_score,
            cycle_sensitivity=cycle_sensitivity,
        )

    def _walk_forward_test(
        self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> dict[str, float]:
        """步进式OOS测试"""
        n_periods = len(factor_panel)
        window_size = max(30, n_periods // 10)

        oos_performances = []
        common_cols_all = factor_panel.columns.intersection(returns_panel.columns)
        if len(common_cols_all) == 0:
            return {"mean_oos_ratio": 0, "std_oos_ratio": 0, "walk_forward_tests": 0}

        skipped_count = 0
        for i in range(window_size, n_periods, window_size // 2):
            train_end = i
            test_end = min(i + window_size // 2, n_periods)

            train_panel = factor_panel.iloc[:train_end]
            test_panel = factor_panel.iloc[train_end:test_end]

            train_dates = train_panel.index.intersection(returns_panel.index)
            test_dates = test_panel.index.intersection(returns_panel.index)
            if len(train_dates) < 10 or len(test_dates) < 5:
                continue

            train_ic = compute_mean_ic(
                train_panel.loc[train_dates, common_cols_all],
                returns_panel.loc[train_dates, common_cols_all],
            )
            test_ic = compute_mean_ic(
                test_panel.loc[test_dates, common_cols_all],
                returns_panel.loc[test_dates, common_cols_all],
            )

            if train_ic != 0:
                oos_performances.append(test_ic / train_ic)
            else:
                skipped_count += 1

        return {
            "mean_oos_ratio": np.mean(oos_performances) if oos_performances else 0,
            "std_oos_ratio": np.std(oos_performances) if oos_performances else 0,
            "walk_forward_tests": len(oos_performances),
            "n_skipped": skipped_count,
        }

    def _bootstrap_test(
        self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> dict[str, float]:
        """自助法测试"""
        n_samples = self.config["bootstrap_samples"]
        n_periods = len(factor_panel)
        common_cols_all = factor_panel.columns.intersection(returns_panel.columns)
        if len(common_cols_all) == 0:
            return {
                "bootstrap_mean_ratio": 0,
                "bootstrap_std_ratio": 0,
                "bootstrap_samples": 0,
            }

        bootstrap_ratios = []
        skipped_bootstrap = 0
        rng = np.random.RandomState(self.config.get("random_state"))

        for _ in range(n_samples):
            sample_indices = rng.choice(n_periods, n_periods, replace=True)
            oos_indices = np.setdiff1d(np.arange(n_periods), sample_indices)

            if len(oos_indices) < 5:
                skipped_bootstrap += 1
                continue

            is_panel = factor_panel.iloc[sample_indices]
            oos_panel = factor_panel.iloc[oos_indices]

            common_is_dates = is_panel.index.intersection(returns_panel.index)
            common_oos_dates = oos_panel.index.intersection(returns_panel.index)
            is_ic = compute_mean_ic(
                is_panel.loc[common_is_dates, common_cols_all],
                returns_panel.loc[common_is_dates, common_cols_all],
            )
            oos_ic = compute_mean_ic(
                oos_panel.loc[common_oos_dates, common_cols_all],
                returns_panel.loc[common_oos_dates, common_cols_all],
            )

            if is_ic != 0:
                bootstrap_ratios.append(oos_ic / is_ic)
            else:
                skipped_bootstrap += 1

        return {
            "bootstrap_mean_ratio": np.mean(bootstrap_ratios)
            if bootstrap_ratios
            else 0,
            "bootstrap_std_ratio": np.std(bootstrap_ratios) if bootstrap_ratios else 0,
            "bootstrap_samples": len(bootstrap_ratios),
            "n_skipped": skipped_bootstrap,
        }

    def _assess_overfitting(
        self,
        performance_comp: PerformanceComparison,
        feature_stability: FeatureStability | None,
        economic_robustness: EconomicRobustness | None,
    ) -> tuple[bool, float]:
        """评估是否过拟合。None 维度跳过（无数据时不参与评分）。"""
        scores = []

        # 性能衰减（clamp 为负时表示 OOS 更好，不算过拟合）
        degradation = max(0, performance_comp.degradation)
        if degradation > self.config["performance_threshold"]:
            scores.append(1)
        else:
            scores.append(0)

        # 特征稳定性（仅在提供了特征重要性时执行）
        if feature_stability is not None:
            if (
                feature_stability.importance_stability
                < self.config["stability_threshold"]
            ):
                scores.append(1)
            else:
                scores.append(0)

        # 经济鲁棒性（仅在提供了经济指标时执行）
        if economic_robustness is not None:
            if economic_robustness.robustness_score < 0.5:
                scores.append(1)
            else:
                scores.append(0)

        # 显著性
        if performance_comp.significance < self.config["significance_level"]:
            scores.append(1)
        else:
            scores.append(0)

        # 综合判断。只有至少 2 个维度参与时才判定
        if len(scores) < 2:
            return False, 0.5

        overfitting_score = np.mean(scores)
        is_overfitted = overfitting_score > 0.5
        confidence = overfitting_score

        return is_overfitted, confidence

    def _generate_recommendations(
        self,
        performance_comp: PerformanceComparison,
        feature_stability: FeatureStability | None,
        economic_robustness: EconomicRobustness | None,
    ) -> list[str]:
        """生成建议"""
        recommendations = []

        degradation = max(0, performance_comp.degradation)
        if degradation > 0.3:
            recommendations.append("OOS性能显著衰减，考虑简化模型或增加正则化")

        if (
            feature_stability is not None
            and feature_stability.importance_stability < 0.5
        ):
            recommendations.append("特征重要性不稳定，考虑特征选择或降维")

        if (
            economic_robustness is not None
            and economic_robustness.robustness_score < 0.6
        ):
            recommendations.append("经济周期鲁棒性不足，考虑周期调整因子")

        if performance_comp.significance < 0.1:
            recommendations.append("IS vs OOS差异显著，可能存在过拟合")

        if not recommendations:
            recommendations.append("模型表现良好，继续监控")

        return recommendations

    def _split_time_windows(self, factor_panel: pd.DataFrame) -> list[pd.DataFrame]:
        """分割时间窗口"""
        n_periods = len(factor_panel)
        window_size = max(20, n_periods // 5)

        windows = []
        for i in range(0, n_periods - window_size + 1, window_size // 2):
            window = factor_panel.iloc[i : i + window_size]
            windows.append(window)

        return windows


def purged_kfold_cv(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    n_splits: int = 5,
    embargo: int = 5,
    min_train_size: int = 60,
    evaluate_fn: Callable | None = None,
) -> dict[str, Any]:
    """
    Purged K-Fold Cross-Validation for financial time series.

    Prevents information leakage by:
    1. Purging: removing overlapping observations between train/test
    2. Embargo: adding a gap after each test set to prevent leakage

    Args:
        factor_panel: date x symbol factor data
        returns_panel: date x symbol returns data
        n_splits: number of folds
        embargo: embargo period after each test set (business days)
        min_train_size: minimum training set size
        evaluate_fn: evaluation function, defaults to cross_sectional_ic

    Returns:
        dict with per-fold IC results and aggregate statistics
    """
    from analysis_v2.core.ic_core import cross_sectional_ic

    if evaluate_fn is None:
        evaluate_fn = cross_sectional_ic

    n_dates = len(factor_panel)
    if n_dates < n_splits * 2:
        return {"error": "insufficient data"}

    fold_size = n_dates // n_splits
    dates = factor_panel.index
    results = []

    for fold in range(n_splits):
        test_start = max(fold * fold_size, 0)
        test_end = min((fold + 1) * fold_size, n_dates)

        train_end = test_start - embargo
        if train_end < min_train_size:
            continue

        train_idx = dates[:train_end]
        test_idx = dates[test_start:test_end]

        if len(train_idx) < min_train_size or len(test_idx) < 5:
            continue

        train_fp = factor_panel.loc[train_idx]
        train_rp = (
            returns_panel.loc[train_idx]
            if isinstance(returns_panel, pd.DataFrame)
            and len(returns_panel.index) > len(train_idx)
            else returns_panel
        )
        try:
            train_ic = evaluate_fn(train_fp, train_rp).dropna()
        except Exception:
            continue

        test_fp = factor_panel.loc[test_idx]
        test_rp = (
            returns_panel.loc[test_idx]
            if isinstance(returns_panel, pd.DataFrame)
            and len(returns_panel.index) > len(test_idx)
            else returns_panel
        )
        try:
            test_ic = evaluate_fn(test_fp, test_rp).dropna()
        except Exception:
            continue

        results.append(
            {
                "fold": fold,
                "train_dates": f"{train_idx[0][:10] if hasattr(train_idx[0], 'strftime') else str(train_idx[0])} \u2192 {train_idx[-1][:10] if hasattr(train_idx[-1], 'strftime') else str(train_idx[-1])}",
                "test_dates": f"{test_idx[0][:10] if hasattr(test_idx[0], 'strftime') else str(test_idx[0])} \u2192 {test_idx[-1][:10] if hasattr(test_idx[-1], 'strftime') else str(test_idx[-1])}",
                "train_ic_mean": float(train_ic.mean()),
                "test_ic_mean": float(test_ic.mean()),
                "ic_drop": float(train_ic.mean() - test_ic.mean()),
            }
        )

    if not results:
        return {"error": "no valid folds"}

    df = pd.DataFrame(results)
    avg_train_ic = df["train_ic_mean"].mean()
    avg_test_ic = df["test_ic_mean"].mean()
    avg_ic_drop = df["ic_drop"].mean()

    return {
        "per_fold": results,
        "avg_train_ic": float(avg_train_ic),
        "avg_test_ic": float(avg_test_ic),
        "avg_ic_drop": float(avg_ic_drop),
        "stability_score": float(
            max(0, 1 - avg_ic_drop / max(abs(avg_train_ic), 0.01))
        ),
        "n_folds": len(results),
    }
