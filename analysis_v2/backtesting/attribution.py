"""
归因分析模块

Provides:
- Brinson-Hood-Beebower 绩效归因 (配置效应 + 选择效应 + 交互效应)
- 因子暴露归因 (时间序列回归)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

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

    port_total_ret = (
        portfolio_returns.loc[common_dates, common_sectors].sum(axis=1).mean()
        if not portfolio_returns.empty
        else 0.0
    )
    bench_total_ret = (
        benchmark_returns.loc[common_dates, common_sectors].sum(axis=1).mean()
        if not benchmark_returns.empty
        else 0.0
    )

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
    except Exception as e:  # noqa: BLE001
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
