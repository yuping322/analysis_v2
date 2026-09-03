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

from analysis_v2.core import ic_core
from analysis_v2.core.eval_config import QualityGateConfig
from analysis_v2.evaluation.statistics.facade import (
    FactorEval,  # Bug fix: IC=0 in QualityGate pipeline
)

from ..statistics import (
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
        pos_count = (x >= 0).sum()
        neg_count = (x < 0).sum()
        if pos_count == 0 or neg_count == 0:
            q = pd.Series(
                pd.qcut(x, quantiles, labels=False, duplicates="drop") + 1,
                index=x.index,
            )
        else:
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
    result = (ranks * quantiles).clip(0, quantiles - 1e-10)
    # np.floor 后才是合法的整数分位标号（0..quantiles-1）——之前少了这一步，
    # `.astype("Int64")` 是安全转换，遇到 2.73 这种非整数浮点值会直接抛
    # TypeError，而不是像 int() 那样截断，这个函数在没有单测覆盖的情况下
    # 一直是坏的（本仓库里此前没有任何调用方）。
    result = np.floor(result)
    return result.where(result.notna(), pd.NA).astype("Int64") + 1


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
    upper = mean_returns.get(upper_quant)
    lower = mean_returns.get(lower_quant)
    if upper is None or lower is None:
        return pd.Series(dtype=float, index=mean_returns.columns), None
    mean_return_difference = upper - lower
    if std_err is None:
        return mean_return_difference, None
    std1 = std_err.get(upper_quant)
    std2 = std_err.get(lower_quant)
    if std1 is None or std2 is None:
        return mean_return_difference, None
    joint_std_err = np.sqrt(std1**2 + std2**2)
    return mean_return_difference, joint_std_err


class QualityAnalyzer:
    """
    升级版质量检验门

    提供全面的因子质量评估，包括IC分析、分组收益、稳定性和容量估算。

    历史名 QualityGate 保留为别名（见文件尾）；"Gate" 一词现专指
    analysis_v2.evaluation.gates/ 下实现 Gate 接口的类
    （如 gates/quality_gate.QualityGateWrapper，它封装的就是这个类）。
    """

    def __init__(self, config: QualityGateConfig | dict[str, Any] | None = None):
        if isinstance(config, QualityGateConfig):
            self.config = config.to_quality_gate_dict()
        else:
            defaults = QualityGateConfig().to_quality_gate_dict()
            defaults.update(config or {})
            self.config = defaults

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
        if isinstance(returns_panel, pd.DataFrame):
            returns_panel = {1: returns_panel}
        elif not isinstance(returns_panel, dict):
            msg = f"returns_panel must be a dict[int, pd.DataFrame] or pd.DataFrame, got {type(returns_panel).__name__}"
            raise TypeError(msg)
        warnings: list[str] = []
        recommendations: list[str] = []

        periods = self.config.get("periods", [1])
        primary_returns = returns_panel[periods[0]]

        ic_result = self._analyze_ic(factor_panel, primary_returns, returns_panel)
        group_result = self._analyze_group_returns(factor_panel, primary_returns)
        stability_result = self._analyze_stability(
            factor_panel, primary_returns, ic_result
        )
        capacity_result = self._analyze_capacity(factor_panel)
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
        fp_index, rp_index = ic_core.align_datetime_index(
            factor_panel.index, primary_returns.index
        )
        common_dates = fp_index.intersection(rp_index)
        common_symbols = factor_panel.columns.intersection(primary_returns.columns)

        # Bug fix (P0): if intersection is empty AND columns look like mixed-case
        # symbols (str dtype), normalize both sides to uppercase and retry.
        #
        # This same rp_map must also be applied to every period in
        # returns_by_period below (not just primary_returns) — they're all
        # built from the same close panel via build_returns_panel(), so they
        # share primary_returns' original column universe/case. A prior
        # version only renamed primary_returns, so ic_by_period's non-primary
        # periods (period != self.config["periods"][0]) kept comparing a
        # now-uppercased factor_panel against still-mixed-case rp, silently
        # finding zero common columns and dropping that period from
        # ic_by_period instead of raising — the exact case-mismatch bug this
        # block exists to fix, just left open for every period but the first.
        if len(common_symbols) == 0 and len(factor_panel.columns) > 0:
            try:
                fp_norm = [
                    c.upper() if isinstance(c, str) else c for c in factor_panel.columns
                ]
                rp_norm = [
                    c.upper() if isinstance(c, str) else c
                    for c in primary_returns.columns
                ]
                common_symbols = pd.Index(fp_norm).intersection(pd.Index(rp_norm))
                if len(common_symbols) > 0:
                    fp_map = dict(zip(factor_panel.columns, fp_norm, strict=False))
                    rp_map = dict(zip(primary_returns.columns, rp_norm, strict=False))
                    factor_panel = factor_panel.rename(columns=fp_map)
                    primary_returns = primary_returns.rename(columns=rp_map)
                    if returns_by_period is not None and isinstance(
                        returns_by_period, dict
                    ):
                        returns_by_period = {
                            period: rp.rename(columns=rp_map)
                            for period, rp in returns_by_period.items()
                        }
            except Exception:
                pass

        if len(common_dates) < self.config["min_periods"] or len(common_symbols) == 0:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        # Bug fix (Phase 1): use FactorEval.ic with already-computed
        # common_dates/common_symbols (verified to give correct IC=0.093 for cr_20
        # when raw cross_sectional_ic returned 0 through the pipeline).
        _ev = FactorEval()
        rank_ic_series = _ev.ic(
            factor_panel.loc[common_dates, common_symbols],
            primary_returns.loc[common_dates, common_symbols],
            min_stocks=self.config.get("min_stocks", 30),
        )
        valid_ic = rank_ic_series.dropna()

        if len(valid_ic) == 0:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        ic_mean = ic_core.ic_mean(valid_ic)
        ic_std = ic_core.ic_std(valid_ic)
        ic_ir = ic_core.ic_ir(valid_ic)
        ic_positive_ratio = ic_core.ic_positive_ratio(valid_ic)
        ic_significance = ic_core.ic_significance(valid_ic)
        n_valid = len(valid_ic)
        t_stat = (
            ic_mean / (ic_std / max(np.sqrt(n_valid), 1e-15))
            if ic_std > 0 and n_valid > 0
            else 0.0
        )

        ic_decay_val = ic_core.ic_decay(valid_ic)
        hl = ic_core.ic_half_life(valid_ic)

        ci_lower, ci_upper = ic_core.ic_confidence_interval(valid_ic)
        nw_t_stat, nw_p_value = ic_core.ic_newey_west_tstat(valid_ic)

        ic_by_period = {self.config["periods"][0]: ic_mean}
        monthly_ic = None
        if returns_by_period is not None and isinstance(returns_by_period, dict):
            ic_by_period = {}
            for period, rp in returns_by_period.items():
                ic_series = ic_core.cross_sectional_ic(factor_panel, rp)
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
        fp_index, rp_index = ic_core.align_datetime_index(
            factor_panel.index, returns_panel.index
        )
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

        if merged.index.names[0] is None and merged.index.names[1] is None:
            merged.index = merged.index.set_names(["date", "symbol"])
        elif merged.index.names[0] != "date" or merged.index.names[1] != "symbol":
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

    def _calculate_score(
        self,
        ic_result: ICResult,
        group_result: GroupReturnResult,
        stability_result: StabilityResult,
        capacity_result: CapacityResult,
    ) -> float:
        """合成 0–100 质量分（单元测试与诊断用，不是证书的官方评级）。

        因子证书上实际展示的评级来自 `evaluation.statistics.scoring.
        FactorScorer`（UnifiedEvaluator 的 Step 3 阶段调用，见
        reporting/unified.py），这里这套 tanh 加权公式独立存在，权重和分档
        都和 FactorScorer 不同，仅供本模块单测/调试读取中间质量分使用。
        统一成一套评分口径需要先确定"哪套权重是研究口径认可的"，是需要
        人工拍板的问题而不是可以单方面判定对错的代码 bug，故未合并——
        只在此注明，避免被误认为是和 FactorScorer 等价的权威评分。
        """
        ic_part = 50.0 + 50.0 * float(np.tanh(ic_result.ic_mean * 15.0))
        grp_part = 50.0 + 50.0 * float(np.tanh(group_result.spread_return * 80.0))
        stb_part = 50.0 + 50.0 * float(
            np.tanh(
                (
                    0.0
                    if pd.isna(stability_result.rolling_ic_mean)
                    else stability_result.rolling_ic_mean
                )
                * 15.0
            )
        )
        cap_part = float(
            np.clip(
                40.0
                + 30.0
                * float(
                    np.tanh(np.log1p(max(capacity_result.dollar_capacity, 0.0) / 1e8))
                ),
                0.0,
                100.0,
            )
        )
        score = (ic_part + grp_part + stb_part + cap_part) / 4.0
        return float(np.clip(score, 0.0, 100.0))

    def _calculate_seasonality_score(self, factor_panel: pd.DataFrame) -> float:
        """计算季节性得分"""
        if factor_panel.empty:
            return 0

        # 月度季节性
        monthly_means = (
            factor_panel.groupby(pd.DatetimeIndex(factor_panel.index).month)
            .mean()
            .mean(axis=1)
        )
        return (
            monthly_means.std() / monthly_means.abs().mean()
            if monthly_means.abs().mean() > 0
            else 0
        )

    def _determine_status(
        self,
        ic_result: ICResult,
        group_result: GroupReturnResult,
        stability_result: StabilityResult,
        capacity_result: CapacityResult,
        warnings: list[str],
        recommendations: list[str],
    ) -> str:
        status = "PASSED"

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

        if abs(group_result.spread_return) < self.config["spread_threshold"]:
            warnings.append(f"分组利差过小: {group_result.spread_return:.3f}")
            status = "WARNING"

        if group_result.spread_t_stat < self.config["spread_t_threshold"]:
            warnings.append(f"分组利差t统计不显著: {group_result.spread_t_stat:.2f}")
            status = "WARNING"

        if stability_result.seasonality_score > self.config["seasonality_max"]:
            warnings.append(f"季节性过强: {stability_result.seasonality_score:.3f}")
            recommendations.append("考虑季节性调整")

        if stability_result.turnover_ratio > self.config["turnover_max"]:
            warnings.append(f"因子换手率过高: {stability_result.turnover_ratio:.3f}")
            recommendations.append("考虑降低因子频率")

        if capacity_result.adv_based_capacity < self.config["capacity_min"]:
            warnings.append(f"容量过小: {capacity_result.adv_based_capacity:,.0f}")
            recommendations.append("评估容量限制")

        return status

    def _calculate_turnover_ratio(self, factor_panel: pd.DataFrame) -> float:
        """顶部分位持仓换手率（standard/alphalens 口径）。

        之前这里用 `mean(|Δfactor|) / mean(|factor|)` 当换手率代理——那是
        因子取值本身逐日变化的幅度，不是"如果按这个因子选股，持仓会换手
        多少"。真正的持仓换手率取决于顶部分位成分股的进出，跟因子数值的
        绝对变化幅度不是一回事：因子值可以剧烈波动但排名（进而顶部分位
        成分）完全不变，也可以数值几乎不变但排名互换导致持仓全换——旧
        代理在这两种情况下都会算错。本模块顶部已经有正确实现
        `quantile_turnover()`（标准 alphalens 口径：顶部分位成分股集合的
        日度进出比例），改用它而不是维护两套换手率定义。
        """
        if len(factor_panel) < 2:
            return 0

        n_quantiles = 5
        quantile_labels = quantize_factor(factor_panel, quantiles=n_quantiles)
        top_turnover = quantile_turnover(quantile_labels, quantile=n_quantiles)
        return float(top_turnover.mean()) if len(top_turnover) > 0 else 0.0


# [SHIM] 旧名兼容别名 — 新代码请用 QualityAnalyzer。
QualityGate = QualityAnalyzer
