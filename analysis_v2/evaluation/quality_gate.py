"""
质量检验门升级模块

1. 多维度IC分析 (Rank/Pearson/Partial IC)
2. 分组收益分析 (Q1-Q5 spread)
3. 稳定性分析 (rolling IC, seasonality)
4. 容量估算 (ADV-based capacity limits)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.ic_core import (
    cross_sectional_ic,
    ic_confidence_interval,
    ic_decay,
    ic_half_life,
    ic_newey_west_tstat,
)
from .types import (
    CapacityResult,
    GroupReturnResult,
    ICResult,
    QualityGateResult,
    StabilityResult,
)

logger = logging.getLogger(__name__)


# ── Module-level functions (alphalens-compatible copies) ─────────────


def _quantile_row(
    row: pd.Series,
    quantiles: int,
    zero_aware: bool,
) -> pd.Series:
    """单行分位数转换"""
    x = row.dropna()
    if len(x) < quantiles:
        return pd.Series(index=row.index, dtype=float)
    if zero_aware:
        pos = (
            pd.qcut(x[x >= 0], quantiles // 2, labels=False, duplicates="drop")
            + quantiles // 2
            + 1
        )
        neg = pd.qcut(x[x < 0], quantiles // 2, labels=False, duplicates="drop") + 1
        q = pd.concat([pos, neg]).sort_index()
    else:
        q = pd.Series(
            pd.qcut(x, quantiles, labels=False, duplicates="drop") + 1, index=x.index
        )
    result = pd.Series(index=row.index, dtype=float)
    result[q.index] = q.values
    return result


def quantize_factor(
    factor_data: pd.DataFrame,
    quantiles: int = 5,
    by_group: bool = False,
    zero_aware: bool = False,
) -> pd.DataFrame:
    """
    将因子值分位数切分。
    输入: factor_data DataFrame (date x symbol)
    输出: factor_quantile DataFrame (date x symbol -> quantile 1~N)
    """
    if zero_aware:
        return factor_data.apply(
            _quantile_row,
            axis=1,
            quantiles=quantiles,
            zero_aware=zero_aware,
        )
    # 向量化实现，避免逐行 Python 循环 O(n²)
    ranks = factor_data.rank(axis=1, pct=True)
    result = (ranks * quantiles).clip(0, quantiles - 1e-10).astype(int) + 1
    result[factor_data.isna()] = pd.NA
    return result


def quantile_turnover(
    quantile_factor: pd.DataFrame,
    quantile: int,
    period: int = 1,
) -> pd.Series:
    """
    计算特定分位数的换手率。
    输入: quantile_factor DataFrame (date x symbol), quantile label
    输出: 每日换手率 Series
    """
    quant_names = quantile_factor.apply(
        lambda row: set(row[row == quantile].index), axis=1
    )
    name_shifted = quant_names.shift(periods=period)

    def f(xs):
        return 0 if pd.isna(xs) or not isinstance(xs, set) else len(xs)

    new_names = pd.Series(
        [
            a - b if isinstance(a, set) and isinstance(b, set) else set()
            for a, b in zip(quant_names, name_shifted, strict=False)
        ],
        index=quant_names.index,
    ).dropna()

    quant_turnover = new_names.apply(f) / quant_names.apply(f)
    quant_turnover = quant_turnover.replace([np.inf, -np.inf], np.nan).dropna()
    return quant_turnover.rename(quantile)


def factor_rank_autocorrelation(
    factor_panel: pd.DataFrame,
    period: int = 1,
) -> pd.Series:
    """
    计算因子排序自相关性（衡量因子稳定性）。
    输入: factor_panel DataFrame (date x symbol)
    输出: 每日自相关 Series
    """
    asset_ranks = factor_panel.rank(axis=1)
    asset_shifted = asset_ranks.shift(period)
    autocorr = asset_ranks.corrwith(asset_shifted, axis=1)
    return autocorr.dropna()


def compute_mean_returns_spread(
    mean_returns: pd.DataFrame,
    upper_quant: int = 5,
    lower_quant: int = 1,
    std_err: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.Series | None]:
    """
    计算分位数收益多空利差。
    """
    mean_return_difference = (
        mean_returns.loc[upper_quant] - mean_returns.loc[lower_quant]
    )
    if std_err is None:
        return mean_return_difference, None
    std1 = std_err.loc[upper_quant]
    std2 = std_err.loc[lower_quant]
    joint_std_err = np.sqrt(std1**2 + std2**2)
    return mean_return_difference, joint_std_err


class QualityGate:
    """
    升级版质量检验门

    提供全面的因子质量评估，包括IC分析、分组收益、稳定性和容量估算。
    """

    def __init__(self, config: dict[str, Any] | None = None):
        defaults = self._get_default_config()
        defaults.update(config or {})
        self.config = defaults

    def _get_default_config(self) -> dict[str, Any]:
        return {
            "ic_threshold": 0.05,
            "ic_ir_threshold": 0.3,
            "spread_threshold": 0.02,
            "spread_t_threshold": 2.0,
            "capacity_buffer": 0.1,
            "rolling_window": 60,
            "groups": 5,
            "min_periods": 30,
            "periods": [1, 5, 10, 20],
            "avg_adv": 1000000,
            "capacity_min": 100000,
            "seasonality_max": 0.5,
            "turnover_max": 1.0,
        }

    def validate_factor(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: dict[int, pd.DataFrame] | pd.DataFrame,
        factor_name: str = "factor",
    ) -> QualityGateResult:
        """
        验证因子质量 (支持多周期)

        Args:
            factor_panel: 因子面板 (date x symbol)
            returns_panel: 收益面板 dict{period: DataFrame} 或单DataFrame
            factor_name: 因子名称

        Returns:
            质量检验结果
        """
        if not isinstance(factor_panel, pd.DataFrame):
            msg = f"factor_panel must be a pd.DataFrame, got {type(factor_panel).__name__}"
            raise TypeError(msg)
        if not isinstance(returns_panel, dict):
            msg = f"returns_panel must be a dict[int, pd.DataFrame], got {type(returns_panel).__name__}"
            raise TypeError(msg)
        warnings: list[str] = []
        recommendations: list[str] = []

        periods = self.config.get("periods", [1])
        primary_returns = (
            returns_panel[periods[0]]
            if isinstance(returns_panel, dict)
            else returns_panel
        )

        ic_result = self._analyze_ic(factor_panel, primary_returns, returns_panel)
        group_result = self._analyze_group_returns(factor_panel, primary_returns)
        stability_result = self._analyze_stability(
            factor_panel, primary_returns, ic_result
        )
        capacity_result = self._analyze_capacity(factor_panel)
        score = self._calculate_score(
            ic_result, group_result, stability_result, capacity_result
        )
        status = self._determine_status(
            ic_result,
            group_result,
            stability_result,
            capacity_result,
            warnings,
            recommendations,
        )

        return QualityGateResult(
            status=status,
            score=score,
            ic_analysis=ic_result,
            group_analysis=group_result,
            stability_analysis=stability_result,
            capacity_analysis=capacity_result,
            warnings=warnings,
            recommendations=recommendations,
        )

    def _analyze_ic(
        self,
        factor_panel: pd.DataFrame,
        primary_returns: pd.DataFrame,
        returns_by_period: dict[int, pd.DataFrame] | None = None,
    ) -> ICResult:
        """多维度IC分析（支持多周期）"""
        fp_index = factor_panel.index
        rp_index = primary_returns.index

        if isinstance(fp_index, pd.DatetimeIndex) and isinstance(
            rp_index, pd.DatetimeIndex
        ):
            if fp_index.tz is not None and rp_index.tz is None:
                rp_index = rp_index.tz_localize(fp_index.tz)
            elif fp_index.tz is None and rp_index.tz is not None:
                fp_index = fp_index.tz_localize(rp_index.tz)
            elif (
                fp_index.tz is not None
                and rp_index.tz is not None
                and fp_index.tz != rp_index.tz
            ):
                fp_index = fp_index.tz_convert(rp_index.tz)

        common_dates = fp_index.intersection(rp_index)
        common_symbols = factor_panel.columns.intersection(primary_returns.columns)

        if len(common_dates) < self.config["min_periods"]:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        rank_ic_series = cross_sectional_ic(factor_panel, primary_returns)
        valid_ic = rank_ic_series.dropna()

        if len(valid_ic) == 0:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        ic_mean = valid_ic.mean()
        ic_std = valid_ic.std()
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0
        ic_positive_ratio = (valid_ic > 0).mean()
        t_stat, ic_significance = stats.ttest_1samp(valid_ic, 0)

        ic_decay_val = ic_decay(valid_ic)
        hl = ic_half_life(valid_ic)

        ci_lower, ci_upper = ic_confidence_interval(valid_ic)
        nw_t_stat, nw_p_value = ic_newey_west_tstat(valid_ic)

        ic_by_period = {self.config["periods"][0]: ic_mean}
        monthly_ic = None
        if returns_by_period is not None and isinstance(returns_by_period, dict):
            ic_by_period = {}
            for period, rp in returns_by_period.items():
                ic_series = cross_sectional_ic(factor_panel, rp)
                v = ic_series.dropna()
                if len(v) >= self.config["min_periods"]:
                    ic_by_period[period] = float(v.mean())

        if len(valid_ic) > 60:
            try:
                ic_df = pd.DataFrame({"ic": valid_ic})
                ic_df["year"] = ic_df.index.year
                ic_df["month"] = ic_df.index.month
                monthly_ic = ic_df.pivot_table(
                    values="ic", index="year", columns="month", aggfunc="mean"
                )
            except Exception as exc:
                logger.debug("Monthly IC pivot table failed: %s", exc)

        return ICResult(
            ic_mean=ic_mean,
            ic_std=ic_std,
            ic_ir=ic_ir,
            ic_positive_ratio=ic_positive_ratio,
            ic_significance=ic_significance,
            rolling_ic=valid_ic,
            ic_decay=ic_decay_val,
            t_stat=t_stat,
            ic_by_period=ic_by_period,
            ic_half_life=hl,
            ic_ci_lower=ci_lower,
            ic_ci_upper=ci_upper,
            ic_nw_t_stat=nw_t_stat,
            ic_nw_p_value=nw_p_value,
            monthly_ic=monthly_ic,
        )

    def _analyze_group_returns(
        self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> GroupReturnResult:
        """分组收益分析（含 Q1-Q5、单调性、多空累积，向量化实现）"""
        fp_index = factor_panel.index
        rp_index = returns_panel.index

        if isinstance(fp_index, pd.DatetimeIndex) and isinstance(
            rp_index, pd.DatetimeIndex
        ):
            if fp_index.tz is not None and rp_index.tz is None:
                rp_index = rp_index.tz_localize(fp_index.tz)
            elif fp_index.tz is None and rp_index.tz is not None:
                fp_index = fp_index.tz_localize(rp_index.tz)
            elif (
                fp_index.tz is not None
                and rp_index.tz is not None
                and fp_index.tz != rp_index.tz
            ):
                fp_index = fp_index.tz_convert(rp_index.tz)

        common_dates = fp_index.intersection(rp_index)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)

        if len(common_dates) < self.config["min_periods"]:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        factor_aligned = factor_panel.loc[common_dates, common_symbols]
        returns_aligned = returns_panel.loc[common_dates, common_symbols]
        groups_n = self.config["groups"]

        factor_long = factor_aligned.stack().rename("factor_value")
        returns_long = returns_aligned.stack().rename("ret")
        merged = pd.concat([factor_long, returns_long], axis=1).dropna()

        if merged.empty:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        if merged.index.names == [None, None]:
            merged.index = merged.index.set_names(["date", "symbol"])

        def assign_quantiles(x):
            q = pd.qcut(x, groups_n, labels=False, duplicates="drop") + 1
            if q.isna().all():
                q = pd.Series([groups_n // 2 + 1] * len(x), index=x.index)
            return q

        merged["quantile"] = merged.groupby(level="date")["factor_value"].transform(
            assign_quantiles
        )
        merged = merged.dropna(subset=["quantile"])

        if merged.empty:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        grp_returns = merged.groupby(["date", "quantile"])["ret"].mean()

        spread_series_list = []
        for date in common_dates:
            if date in grp_returns.index.get_level_values("date"):
                day_data = grp_returns.loc[date]
                if 1 in day_data.index and groups_n in day_data.index:
                    spread_series_list.append(day_data[groups_n] - day_data[1])

        if not spread_series_list:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        ss_array = np.array(spread_series_list)

        q1_return = (
            float(grp_returns.xs(1, level="quantile").mean())
            if 1 in grp_returns.index.get_level_values("quantile")
            else 0.0
        )
        q5_return = (
            float(grp_returns.xs(groups_n, level="quantile").mean())
            if groups_n in grp_returns.index.get_level_values("quantile")
            else 0.0
        )
        spread_return = q5_return - q1_return

        spread_t_stat = stats.ttest_1samp(ss_array, 0)[0] if len(ss_array) > 1 else 0
        annualized_spread = spread_return * 252
        cumulative = np.cumsum(ss_array)
        max_drawdown = (cumulative - np.maximum.accumulate(cumulative)).min()

        q_returns = {}
        for g in range(1, groups_n + 1):
            if g in grp_returns.index.get_level_values("quantile"):
                q_returns[f"Q{g}"] = float(grp_returns.xs(g, level="quantile").mean())
            else:
                q_returns[f"Q{g}"] = 0.0

        mean_by_q = np.array([q_returns[f"Q{g}"] for g in range(1, groups_n + 1)])
        try:
            monotonicity = (
                float(stats.spearmanr(mean_by_q, np.arange(1, groups_n + 1))[0])
                if len(mean_by_q) >= 2
                else 0.0
            )
        except Exception:
            monotonicity = 0.0
        if np.isnan(monotonicity):
            monotonicity = 0.0

        cum_series = pd.Series(
            np.cumprod(1 + ss_array),
            index=common_dates[: len(ss_array)],
            name="spread_cum",
        )

        return GroupReturnResult(
            q1_return=q1_return,
            q5_return=q5_return,
            spread_return=spread_return,
            spread_t_stat=spread_t_stat,
            annualized_spread=annualized_spread,
            max_drawdown=max_drawdown,
            q_returns=q_returns,
            cumulative_returns=cum_series,
            monotonicity=monotonicity,
        )

    def _analyze_stability(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        ic_result: ICResult | None = None,
    ) -> StabilityResult:
        """稳定性分析（含滚动IC、自相关、季节性）"""
        if ic_result is None:
            ic_result = self._analyze_ic(factor_panel, returns_panel)

        win = self.config["rolling_window"]
        rolling_ic_ts = None
        if len(ic_result.rolling_ic) >= win:
            rolling_ic_ts = ic_result.rolling_ic.rolling(win).mean()
            rolling_ic_mean = rolling_ic_ts.iloc[-1]
            rolling_ic_std = ic_result.rolling_ic.rolling(win).std().iloc[-1]
        else:
            rolling_ic_mean = ic_result.ic_mean
            rolling_ic_std = ic_result.ic_std

        seasonality_score = self._calculate_seasonality_score(factor_panel)
        turnover_ratio = self._calculate_turnover_ratio(factor_panel)

        return StabilityResult(
            rolling_ic_mean=rolling_ic_mean,
            rolling_ic_std=rolling_ic_std,
            seasonality_score=seasonality_score,
            turnover_ratio=turnover_ratio,
            rolling_ic_ts=rolling_ic_ts,
        )

    def _analyze_capacity(self, factor_panel: pd.DataFrame) -> CapacityResult:
        """容量估算 + 覆盖率 + 分布统计"""
        factor_values = factor_panel.stack().dropna()
        if len(factor_values) == 0:
            return CapacityResult(0, 0, 0, 0)

        avg_adv = self.config["avg_adv"]
        factor_range = factor_values.quantile(0.95) - factor_values.quantile(0.05)
        adv_based_capacity = (
            avg_adv * abs(factor_range) * 100 if factor_range != 0 else 0
        )
        dollar_capacity = adv_based_capacity * 30
        position_limit = adv_based_capacity * 0.1
        turnover_capacity = dollar_capacity / 10

        total_stocks = factor_panel.shape[1]
        effective = factor_panel.notna().sum(axis=1)
        coverage_ratio = effective.mean() / total_stocks if total_stocks > 0 else 0
        avg_effective = effective.mean()

        value_dist = {
            "p5": float(factor_values.quantile(0.05)),
            "p25": float(factor_values.quantile(0.25)),
            "p50": float(factor_values.quantile(0.50)),
            "p75": float(factor_values.quantile(0.75)),
            "p95": float(factor_values.quantile(0.95)),
        }

        return CapacityResult(
            adv_based_capacity=adv_based_capacity,
            dollar_capacity=dollar_capacity,
            position_limit=position_limit,
            turnover_capacity=turnover_capacity,
            coverage_ratio=coverage_ratio,
            avg_effective_stocks=avg_effective,
            value_distribution=value_dist,
        )

    def _calculate_seasonality_score(self, factor_panel: pd.DataFrame) -> float:
        """计算季节性得分"""
        if factor_panel.empty:
            return 0

        # 月度季节性
        monthly_means = (
            factor_panel.groupby(factor_panel.index.month).mean().mean(axis=1)
        )
        return (
            monthly_means.std() / monthly_means.abs().mean()
            if monthly_means.abs().mean() > 0
            else 0
        )

    def _calculate_turnover_ratio(self, factor_panel: pd.DataFrame) -> float:
        """计算因子换手率"""
        if len(factor_panel) < 2:
            return 0

        # 计算相邻时期的因子变化
        changes = factor_panel.diff().abs()
        avg_change = changes.mean().mean()

        # 相对换手率
        avg_value = factor_panel.abs().mean().mean()
        return avg_change / avg_value if avg_value > 0 else 0

    def _calculate_score(
        self,
        ic_result: ICResult,
        group_result: GroupReturnResult,
        stability_result: StabilityResult,
        capacity_result: CapacityResult,
    ) -> float:
        """计算综合得分 (0-100)"""
        score = 0

        # IC得分 (40%)
        ic_score = min(100, max(0, abs(ic_result.ic_ir) * 100))
        score += ic_score * 0.4

        # 分组收益得分 (30%)
        spread_score = min(
            100, max(0, group_result.spread_return * 10000)
        )  # 转换为百分比
        score += spread_score * 0.3

        # 稳定性得分 (20%)
        stability_score = max(0, 100 - stability_result.seasonality_score * 100)
        score += stability_score * 0.2

        # 容量得分 (10%)
        capacity_score = min(
            100, max(0, capacity_result.adv_based_capacity / 1000000 * 10)
        )
        score += capacity_score * 0.1

        return score

    def _determine_status(
        self,
        ic_result: ICResult,
        group_result: GroupReturnResult,
        stability_result: StabilityResult,
        capacity_result: CapacityResult,
        warnings: list[str],
        recommendations: list[str],
    ) -> str:
        """确定检验状态"""
        status = "PASSED"

        # IC检查
        if ic_result.ic_ir < self.config["ic_ir_threshold"]:
            warnings.append(f"IC IR过低: {ic_result.ic_ir:.3f}")
            status = "WARNING"

        if ic_result.ic_significance > 0.05 or ic_result.t_stat < 0:
            if ic_result.t_stat < 0:
                warnings.append(
                    f"IC方向错误 (t={ic_result.t_stat:.2f}, p={ic_result.ic_significance:.3f})"
                )
            else:
                warnings.append(f"IC不显著 (p={ic_result.ic_significance:.3f})")
            status = "FAILED"

        # 分组收益检查
        if abs(group_result.spread_return) < self.config["spread_threshold"]:
            warnings.append(f"分组利差过小: {group_result.spread_return:.3f}")
            status = "WARNING"

        if group_result.spread_t_stat < self.config["spread_t_threshold"]:
            warnings.append(f"分组利差t统计不显著: {group_result.spread_t_stat:.2f}")
            status = "WARNING"

        # 稳定性检查
        if stability_result.seasonality_score > self.config["seasonality_max"]:
            warnings.append(f"季节性过强: {stability_result.seasonality_score:.3f}")
            recommendations.append("考虑季节性调整")

        if stability_result.turnover_ratio > self.config["turnover_max"]:
            warnings.append(f"因子换手率过高: {stability_result.turnover_ratio:.3f}")
            recommendations.append("考虑降低因子频率")

        # 容量检查
        if capacity_result.adv_based_capacity < self.config["capacity_min"]:
            warnings.append(f"容量过小: {capacity_result.adv_based_capacity:,.0f}")
            recommendations.append("评估容量限制")

        return status

    def apply_fdr_correction(
        self, gate_results: list[QualityGateResult], alpha: float | None = None
    ) -> list[QualityGateResult]:
        """
        对多个因子的检验结果做 FDR (Benjamini-Hochberg) 校正，控制假阳性。
        """
        from statsmodels.stats.multitest import fdrcorrection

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
        for idx, rej, fdr_p in zip(valid_indices, rejected, fdr_pvals, strict=False):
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
                ic_by_period=ic.ic_by_period,
                ic_half_life=ic.ic_half_life,
                ic_ci_lower=ic.ic_ci_lower,
                ic_ci_upper=ic.ic_ci_upper,
                ic_nw_t_stat=ic.ic_nw_t_stat,
                ic_nw_p_value=ic.ic_nw_p_value,
                monthly_ic=ic.monthly_ic,
            )
            new_status = result.status
            if not rej and result.status == "PASSED":
                new_status = "WARNING"
                result.warnings.append(f"FDR 校正未通过 (adjusted p={fdr_p:.4f})")
                result.recommendations.append(
                    "多重比较后不再显著，考虑降低因子数量或提高阈值"
                )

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
        return updated
