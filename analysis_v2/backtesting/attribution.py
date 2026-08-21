"""
归因分析模块

Provides:
- Brinson-Hood-Beebower 绩效归因 (配置效应 + 选择效应 + 交互效应)
- 因子暴露归因 (时间序列回归)
- 日频超额多期归因链 (风格/行业/特异/交易成本, Carino 链接, T10)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import statsmodels.api as sm

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from analysis_v2.factors.risk_model.model import RiskModel

logger = logging.getLogger(__name__)

_MIN_OBS_FOR_REGRESSION = 20


@dataclass
class BrinsonAttribution:
    """
    Brinson 归因结果

    total_return = allocation_return + selection_return + interaction_return
    """

    total_return: float
    allocation_return: float
    selection_return: float
    interaction_return: float
    allocation_details: pd.DataFrame
    selection_details: pd.DataFrame
    interaction_details: pd.DataFrame
    period: str = ""


@dataclass
class FactorAttribution:
    """
    因子归因结果
    通过对 portfolio_returns ~ factor_returns 做时间序列 OLS 得到。
    """

    alpha_annualized: float
    factor_loadings: dict[str, float]
    factor_contributions: dict[str, float]
    r_squared: float
    residual_volatility: float
    regression_summary: str = ""


def brinson_attribution(
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    portfolio_returns: pd.DataFrame,
    benchmark_returns: pd.DataFrame,
) -> BrinsonAttribution:
    """
    Brinson-Hood-Beebower 绩效归因.

    将超额收益分解为:
    - Allocation effect: 行业配置决策的贡献
    - Selection effect: 行业内选股决策的贡献
    - Interaction effect: 配置与选股的交互作用

    Args:
        portfolio_weights: date x sector, 组合在各行业的权重
        benchmark_weights: date x sector, 基准在各行业的权重
        portfolio_returns: date x sector, 组合在各行业的收益
        benchmark_returns: date x sector, 基准在各行业的收益

    Returns:
        BrinsonAttribution
    """
    # 对齐数据
    common_dates = (
        portfolio_weights.index.intersection(benchmark_weights.index)
        .intersection(portfolio_returns.index)
        .intersection(benchmark_returns.index)
    )

    common_sectors = (
        portfolio_weights.columns.intersection(benchmark_weights.columns)
        .intersection(portfolio_returns.columns)
        .intersection(benchmark_returns.columns)
    )

    if len(common_dates) == 0 or len(common_sectors) == 0:
        empty = pd.DataFrame()
        return BrinsonAttribution(
            total_return=0.0,
            allocation_return=0.0,
            selection_return=0.0,
            interaction_return=0.0,
            allocation_details=empty,
            selection_details=empty,
            interaction_details=empty,
        )

    pw = portfolio_weights.loc[common_dates, common_sectors]
    bw = benchmark_weights.loc[common_dates, common_sectors]
    pr = portfolio_returns.loc[common_dates, common_sectors]
    br = benchmark_returns.loc[common_dates, common_sectors]

    allocation = (pw - bw) * br
    selection = bw * (pr - br)
    interaction = (pw - bw) * (pr - br)

    daily_allocation = allocation.sum(axis=1).mean()
    daily_selection = selection.sum(axis=1).mean()
    daily_interaction = interaction.sum(axis=1).mean()

    port_total_ret = (pw * pr).sum(axis=1).mean()
    bench_total_ret = (bw * br).sum(axis=1).mean()

    allocation_detail = allocation.mean().to_frame("allocation_effect")
    selection_detail = selection.mean().to_frame("selection_effect")
    interaction_detail = interaction.mean().to_frame("interaction_effect")

    return BrinsonAttribution(
        total_return=float(port_total_ret - bench_total_ret),
        allocation_return=float(daily_allocation),
        selection_return=float(daily_selection),
        interaction_return=float(daily_interaction),
        allocation_details=allocation_detail,
        selection_details=selection_detail,
        interaction_details=interaction_detail,
    )


def factor_attribution(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.03,
) -> FactorAttribution:
    """
    因子归因: 时间序列 OLS 回归

    模型: R_p - R_f = alpha + beta_1 * F_1 + ... + beta_k * F_k + epsilon

    Args:
        portfolio_returns: 组合日收益率序列
        factor_returns: 因子收益率 DataFrame (date x factor)
        risk_free_rate: 年化无风险利率

    Returns:
        FactorAttribution
    """
    if portfolio_returns.empty or factor_returns.empty:
        return FactorAttribution(
            alpha_annualized=0.0,
            factor_loadings={},
            factor_contributions={},
            r_squared=0.0,
            residual_volatility=0.0,
        )

    # 计算超额收益
    rfr_daily = (1 + risk_free_rate) ** (1 / 252) - 1
    excess_ret = portfolio_returns - rfr_daily

    # 对齐数据
    common_idx = excess_ret.dropna().index.intersection(factor_returns.dropna().index)
    if len(common_idx) < _MIN_OBS_FOR_REGRESSION:
        return FactorAttribution(
            alpha_annualized=0.0,
            factor_loadings={},
            factor_contributions={},
            r_squared=0.0,
            residual_volatility=0.0,
        )

    y = excess_ret.loc[common_idx]
    x = sm.add_constant(factor_returns.loc[common_idx])

    try:
        model = sm.OLS(y, x).fit()

        alpha_annualized = (
            model.params.iloc[0] * 252
            if hasattr(model.params, "iloc")
            else model.params[0] * 252
        )

        factor_names = list(factor_returns.columns)
        if hasattr(model.params, "iloc"):
            loadings = {
                name: float(model.params[name])
                for name in factor_names
                if name in model.params.index
            }
        else:
            loadings = {}
            for _i, name in enumerate(factor_names):
                if name in model.params.index:
                    loadings[name] = float(model.params[name])

        factor_means = factor_returns.loc[common_idx].mean() * 252
        contributions = {}
        for name, beta in loadings.items():
            if name in factor_means.index:
                contributions[name] = float(beta * factor_means[name])

        residual_vol = float(model.resid.std() * np.sqrt(252))

        return FactorAttribution(
            alpha_annualized=float(alpha_annualized),
            factor_loadings=loadings,
            factor_contributions=contributions,
            r_squared=float(model.rsquared),
            residual_volatility=residual_vol,
        )
    except Exception as e:
        logger.warning("Factor attribution OLS failed: %s", e)
        return FactorAttribution(
            alpha_annualized=0.0,
            factor_loadings={},
            factor_contributions={},
            r_squared=0.0,
            residual_volatility=0.0,
        )


def compute_sector_weights_from_holdings(
    holdings_snapshots: list,
    sector_map: dict[str, str],
) -> pd.DataFrame:
    """
    从持仓快照计算日度行业权重矩阵。

    Args:
        holdings_snapshots: list of HoldingSnapshot objects (date + holdings)
        sector_map: {stock_code: sector_name}

    Returns:
        date x sector DataFrame, 每日各行业权重
    """
    daily_weights = {}
    for snapshot in holdings_snapshots:
        date = snapshot.date if hasattr(snapshot, "date") else snapshot.get("date", "")
        holdings = (
            snapshot.holdings
            if hasattr(snapshot, "holdings")
            else snapshot.get("holdings", [])
        )

        sector_weights: dict[str, float] = {}
        for entry in holdings:
            code = entry.code if hasattr(entry, "code") else entry.get("code", "")
            weight = (
                entry.weight if hasattr(entry, "weight") else entry.get("weight", 0.0)
            )
            sector = sector_map.get(code, "Other")
            sector_weights[sector] = sector_weights.get(sector, 0.0) + weight

        daily_weights[date] = sector_weights

    df = pd.DataFrame.from_dict(daily_weights, orient="index").fillna(0)
    return df.div(df.sum(axis=1), axis=0).fillna(0)


# ══════════════════════════════════════════════════════════════════════
# 日频超额多期归因链（T10 §3.1）
#
# 单期分解（依赖 T6 `RiskModel.exposures` / `RiskModel.factor_returns`）：
#
#     超额收益_t = Σ_style 暴露_t·因子收益_t + Σ_industry 暴露_t·因子收益_t
#                 + 特异收益_t − 交易成本_t
#
# 特异收益_t 是残差（gross 超额 − 风格贡献 − 行业贡献），不是另一次独立
# 估计——这让单期恒等式严格成立，不依赖风险模型解释力的高低（T6 判据 2
# 未过关时，特异收益桶会偏大，但恒等式本身不受影响）。
#
# 多期链接选 Carino (1999)，不用对数链接：Carino 调整后的贡献单位仍是
# "算术收益"，跟单期分解、跟同业披露的百分比口径直接可比；对数链接的
# 结果活在对数收益空间，报表里展示前还要再换算一次，容易在这一步引入
# 口径错位。两种方法都能保证恒等式成立，选一种写进文档、不要混用
# （任务文档 §5 风险第 2 条）。
# ══════════════════════════════════════════════════════════════════════


@dataclass
class AttributionPeriod:
    """单期超额收益分解结果。

    ``specific_contribution`` 是残差项（gross 超额 − 风格贡献 − 行业贡献），
    定义即恒等式：``excess_gross == sum(style_contributions) +
    sum(industry_contributions) + specific_contribution`` 严格成立。
    """

    date: pd.Timestamp
    style_contributions: dict[str, float]
    industry_contributions: dict[str, float]
    specific_contribution: float
    cost: float
    portfolio_return: float
    benchmark_return: float
    excess_gross: float
    excess_net: float


@dataclass
class MultiPeriodAttribution:
    """多期 Carino 链接后的归因结果。

    ``identity_error`` = |各期各项 Carino 调整后贡献之和 − 净超额（几何
    累积）|，验收判据要求 < 1e-8（`linked_style_contributions` +
    `linked_industry_contributions` + `linked_specific_contribution` +
    `linked_cost_contribution` 应等于 `total_excess_net`）。

    Pure Alpha 占比 = 特异收益累计 / 总超额累计，同时报告 gross/net 两种
    分母口径（`pure_alpha_ratio_gross` / `pure_alpha_ratio_net`）——
    net 分母含成本，gross 分母不含，避免同业对比时口径错位。
    """

    periods: list[AttributionPeriod]
    linking_method: str
    linked_style_contributions: dict[str, float]
    linked_industry_contributions: dict[str, float]
    linked_specific_contribution: float
    linked_cost_contribution: float
    total_portfolio_return_net: float
    total_portfolio_return_gross: float
    total_benchmark_return: float
    total_excess_net: float
    total_excess_gross: float
    pure_alpha_ratio_net: float
    pure_alpha_ratio_gross: float
    identity_error: float


def _carino_coefficient(r: float, b: float) -> float:
    """Carino (1999) 对数-算术链接系数 ``k = [ln(1+r)-ln(1+b)]/(r-b)``。

    数值稳定写法：直接算 ``log1p(r) - log1p(b)`` 在 r≈b 时会发生相消
    （两个几乎相等的数相减，丢有效数字）；改用 ``x=(r-b)/(1+b)`` 后算
    ``log1p(x)/x``——log1p 本身就是为小 x 设计的稳定实现，不再有相消
    问题。r == b 时 x == 0，取极限值 1.0（ln(1+x)/x → 1）。
    """
    denom = 1.0 + b
    x = (r - b) / denom
    ratio = 1.0 if x == 0.0 else math.log1p(x) / x
    return ratio / denom


def _compound_return(returns: Sequence[float]) -> float:
    """几何复利：Π_t (1+r_t) − 1。"""
    total = 1.0
    for r in returns:
        total *= 1.0 + r
    return total - 1.0


def decompose_excess_period(
    date: pd.Timestamp,
    portfolio_weight: pd.Series,
    benchmark_weight: pd.Series,
    stock_return: pd.Series,
    exposures: pd.DataFrame,
    factor_return: pd.Series,
    style_factors: Sequence[str],
    industry_factors: Sequence[str],
    cost: float = 0.0,
) -> AttributionPeriod:
    """单期超额收益分解（T10 §3.1）。

    Args:
        date: 该期日期。
        portfolio_weight: 组合权重，index=symbol。
        benchmark_weight: 基准权重，index=symbol。
        stock_return: 当日个股收益，index=symbol。
        exposures: 风险模型暴露矩阵 B_t（`RiskModel.exposures`），
            index=symbol，columns=factor。
        factor_return: 当日因子收益（`RiskModel.factor_returns`），
            index=factor。
        style_factors: `exposures` 里属于风格因子的列名。
        industry_factors: `exposures` 里属于行业哑变量的列名。
        cost: 当日交易成本（占组合净值比例，正数）。

    Returns:
        AttributionPeriod。未出现在 `exposures` 里的 symbol（风险模型当天
        没覆盖到）风格/行业暴露按 0 处理，收益仍完整计入 gross 超额，因此
        会被特异收益残差项吸收，不会静默丢失。缺失当日收益的 symbol 按 0
        处理（视为当日无价格变动）。
    """
    universe = portfolio_weight.index.union(benchmark_weight.index).union(
        stock_return.index
    )
    pw = portfolio_weight.reindex(universe).fillna(0.0)
    bw = benchmark_weight.reindex(universe).fillna(0.0)
    ret = stock_return.reindex(universe).fillna(0.0)
    active = pw - bw

    portfolio_return = float((pw * ret).sum())
    benchmark_return = float((bw * ret).sum())
    excess_gross = float((active * ret).sum())

    exp = exposures.reindex(universe).fillna(0.0)

    def _bucket_contributions(names: Sequence[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in names:
            if name not in exp.columns:
                continue
            active_exposure = float((active * exp[name]).sum())
            fr = float(factor_return.get(name, 0.0))
            out[name] = active_exposure * fr
        return out

    style_contributions = _bucket_contributions(style_factors)
    industry_contributions = _bucket_contributions(industry_factors)
    explained = sum(style_contributions.values()) + sum(industry_contributions.values())
    specific_contribution = excess_gross - explained

    return AttributionPeriod(
        date=pd.Timestamp(date),
        style_contributions=style_contributions,
        industry_contributions=industry_contributions,
        specific_contribution=specific_contribution,
        cost=float(cost),
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        excess_gross=excess_gross,
        excess_net=excess_gross - float(cost),
    )


def link_multi_period_attribution(
    periods: Sequence[AttributionPeriod],
) -> MultiPeriodAttribution:
    """Carino (1999) 多期链接（T10 §3.1/§3.2）。

    每期链接系数 ``k_t = [ln(1+r_t)-ln(1+b_t)]/(r_t-b_t)``，全期系数
    ``K`` 用同样公式作用在几何累积的组合/基准收益上；每期每项贡献乘以
    ``k_t/K`` 后再对期求和。r_t/b_t 取净超额口径（组合收益已扣成本），
    style/industry/specific/cost 四项贡献是同一期净超额的线性拆分，
    共用同一组缩放系数（Carino 1999 证明：这样调整后 Σ_t 各项贡献之和
    严格等于总净超额的几何累积，不是近似）。
    """
    if not periods:
        return MultiPeriodAttribution(
            periods=[],
            linking_method="carino",
            linked_style_contributions={},
            linked_industry_contributions={},
            linked_specific_contribution=0.0,
            linked_cost_contribution=0.0,
            total_portfolio_return_net=0.0,
            total_portfolio_return_gross=0.0,
            total_benchmark_return=0.0,
            total_excess_net=0.0,
            total_excess_gross=0.0,
            pure_alpha_ratio_net=float("nan"),
            pure_alpha_ratio_gross=float("nan"),
            identity_error=0.0,
        )

    ordered = sorted(periods, key=lambda p: p.date)
    # r_net_t = 组合收益_t − 成本_t = excess_net_t + benchmark_return_t
    r_net = [p.excess_net + p.benchmark_return for p in ordered]
    r_gross = [p.portfolio_return for p in ordered]
    r_bench = [p.benchmark_return for p in ordered]

    total_p_net = _compound_return(r_net)
    total_p_gross = _compound_return(r_gross)
    total_b = _compound_return(r_bench)
    total_excess_net = total_p_net - total_b
    total_excess_gross = total_p_gross - total_b

    k_total_net = _carino_coefficient(total_p_net, total_b)

    style_names = sorted({name for p in ordered for name in p.style_contributions})
    industry_names = sorted(
        {name for p in ordered for name in p.industry_contributions}
    )
    linked_style: dict[str, float] = dict.fromkeys(style_names, 0.0)
    linked_industry: dict[str, float] = dict.fromkeys(industry_names, 0.0)
    linked_specific = 0.0
    linked_cost = 0.0

    for i, p in enumerate(ordered):
        k_t = _carino_coefficient(r_net[i], r_bench[i])
        scale = k_t / k_total_net if k_total_net != 0.0 else 0.0
        for name in style_names:
            linked_style[name] += scale * p.style_contributions.get(name, 0.0)
        for name in industry_names:
            linked_industry[name] += scale * p.industry_contributions.get(name, 0.0)
        linked_specific += scale * p.specific_contribution
        linked_cost += scale * (-p.cost)

    identity_error = abs(
        sum(linked_style.values())
        + sum(linked_industry.values())
        + linked_specific
        + linked_cost
        - total_excess_net
    )

    pure_alpha_net = (
        linked_specific / total_excess_net
        if abs(total_excess_net) > 1e-12
        else float("nan")
    )
    pure_alpha_gross = (
        linked_specific / total_excess_gross
        if abs(total_excess_gross) > 1e-12
        else float("nan")
    )

    return MultiPeriodAttribution(
        periods=list(ordered),
        linking_method="carino",
        linked_style_contributions=linked_style,
        linked_industry_contributions=linked_industry,
        linked_specific_contribution=linked_specific,
        linked_cost_contribution=linked_cost,
        total_portfolio_return_net=total_p_net,
        total_portfolio_return_gross=total_p_gross,
        total_benchmark_return=total_b,
        total_excess_net=total_excess_net,
        total_excess_gross=total_excess_gross,
        pure_alpha_ratio_net=pure_alpha_net,
        pure_alpha_ratio_gross=pure_alpha_gross,
        identity_error=identity_error,
    )


def compute_multi_period_attribution(
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    stock_returns: pd.DataFrame,
    risk_models: Mapping[pd.Timestamp, RiskModel],
    style_factors: Sequence[str],
    industry_factors: Sequence[str],
    costs: pd.Series | None = None,
) -> MultiPeriodAttribution:
    """端到端多期归因：逐日取 `RiskModel` 做单期分解，再 Carino 链接。

    Args:
        portfolio_weights: date x symbol 组合权重矩阵。
        benchmark_weights: date x symbol 基准权重矩阵。
        stock_returns: date x symbol 个股当日收益矩阵。
        risk_models: 日期 → 该日 `RiskModel`（比如
            `RiskModelHistory.model_at(date)` 逐日算好后收集成 dict）。
            按日期精确匹配，缺快照的日期直接跳过（不伪造暴露）。
        style_factors: 风格因子列名（子集，属于 `RiskModel.exposures`）。
        industry_factors: 行业哑变量因子列名（子集）。
        costs: 日期 → 当日交易成本（占净值比例），缺省当日成本为 0。

    Returns:
        MultiPeriodAttribution。
    """
    periods: list[AttributionPeriod] = []
    for date in portfolio_weights.index:
        if date not in risk_models:
            continue
        rm = risk_models[date]
        factor_return = (
            rm.factor_returns
            if rm.factor_returns is not None
            else pd.Series(dtype=float)
        )
        cost = (
            float(costs.loc[date]) if costs is not None and date in costs.index else 0.0
        )
        period = decompose_excess_period(
            date=date,
            portfolio_weight=portfolio_weights.loc[date],
            benchmark_weight=benchmark_weights.loc[date],
            stock_return=stock_returns.loc[date],
            exposures=rm.exposures,
            factor_return=factor_return,
            style_factors=style_factors,
            industry_factors=industry_factors,
            cost=cost,
        )
        periods.append(period)
    return link_multi_period_attribution(periods)
