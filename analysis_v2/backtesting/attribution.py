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
from scipy import stats as sp_stats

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


# ── L3: 选股能力归因 ─────────────────────────────────────────────────


@dataclass
class StockSelectionAttribution:
    strategy_name: str
    total_selection: float
    top_stocks: list[dict]
    bottom_stocks: list[dict]
    t_stat: float
    p_value: float
    significant: bool
    hit_rate: float
    win_loss_ratio: float


def stock_selection_attribution(
    strategy_name: str,
    holdings: pd.DataFrame,
    stock_returns: pd.DataFrame,
) -> StockSelectionAttribution:
    """
    L3 选股能力归因."""
    common_dates = holdings.index.intersection(stock_returns.index)
    if len(common_dates) < 20:
        return StockSelectionAttribution(
            strategy_name=strategy_name, total_selection=0.0,
            top_stocks=[], bottom_stocks=[], t_stat=0.0, p_value=1.0,
            significant=False, hit_rate=0.0, win_loss_ratio=0.0,
        )

    h = holdings.loc[common_dates]
    sr = stock_returns.loc[common_dates]

    weighted_returns = (h.values * sr.values)
    strategy_pnl = weighted_returns.sum(axis=1)
    total_selection = float(np.mean(strategy_pnl))

    stock_contrib = pd.Series(
        weighted_returns.mean(axis=0), index=sr.columns
    ).sort_values(ascending=False)

    top_n = min(5, len(stock_contrib))
    top_stocks = [
        {"code": str(idx), "contribution": round(float(val), 6)}
        for idx, val in stock_contrib.head(top_n).items()
    ]
    bottom_stocks = [
        {"code": str(idx), "contribution": round(float(val), 6)}
        for idx, val in stock_contrib.tail(top_n).items()
    ]

    daily_selection = pd.Series(strategy_pnl, index=common_dates)
    t_stat = float(daily_selection.mean() / max(daily_selection.std(ddof=0), 1e-10)) * np.sqrt(len(daily_selection))
    p_value = 2.0 * (1.0 - sp_stats.t.cdf(abs(t_stat), df=max(len(daily_selection) - 1, 1)))

    hit_rate = float((daily_selection > 0).mean())
    winners = daily_selection[daily_selection > 0]
    losers = daily_selection[daily_selection < 0]
    win_loss_ratio = float(
        winners.mean() / abs(losers.mean())
        if len(losers) > 0 and abs(losers.mean()) > 1e-10
        else 0.0
    )

    return StockSelectionAttribution(
        strategy_name=strategy_name,
        total_selection=round(total_selection, 6),
        top_stocks=top_stocks,
        bottom_stocks=bottom_stocks,
        t_stat=round(t_stat, 4),
        p_value=round(p_value, 4),
        significant=p_value < 0.05,
        hit_rate=round(hit_rate, 4),
        win_loss_ratio=round(win_loss_ratio, 4),
    )


# ── L4: 交易成本归因 ─────────────────────────────────────────────────


@dataclass
class TransactionCostAttribution:
    strategy_name: str
    turnover: float
    total_cost: float
    impact_cost: float
    commission: float
    stamp_tax: float
    slippage: float
    cost_as_pct_of_return: float
    cost_as_pct_of_nav: float


_DEFAULT_COST_CONFIG = {
    "commission_rate": 0.0003,
    "stamp_tax_rate": 0.0005,
    "slippage_bps": 0.5,
    "impact_coefficient": 0.001,
    "liquidity_tiers": {
        "high": {"threshold": 1e7, "impact_multiplier": 1.0},
        "medium": {"threshold": 1e6, "impact_multiplier": 3.0},
        "low": {"threshold": 0, "impact_multiplier": 10.0},
    },
}


def transaction_cost_attribution(
    strategy_name: str,
    trades: pd.DataFrame,
    nav_series: pd.Series,
    config: dict | None = None,
    trade_volume_col: str = "volume",
    trade_value_col: str = "amount",
    trade_side_col: str = "side",
) -> TransactionCostAttribution:
    """
    L4 交易成本归因.

    将交易成本分解为冲击成本、佣金、印花税、滑点。

    Args:
        strategy_name: 策略名称
        trades: 逐笔成交记录 DataFrame, 需要包含成交金额/量/方向列
        nav_series: 策略净值序列
        config: 成本配置字典
        trade_volume_col: 成交量的列名
        trade_value_col: 成交金额的列名
        trade_side_col: 买卖方向的列名 ('buy'/'sell')

    Returns:
        TransactionCostAttribution
    """
    cfg = {**_DEFAULT_COST_CONFIG, **(config or {})}

    if trades.empty or nav_series.empty:
        return TransactionCostAttribution(
            strategy_name=strategy_name, turnover=0.0, total_cost=0.0,
            impact_cost=0.0, commission=0.0, stamp_tax=0.0, slippage=0.0,
            cost_as_pct_of_return=0.0, cost_as_pct_of_nav=0.0,
        )

    total_value = float(trades[trade_value_col].sum()) if trade_value_col in trades.columns else 0.0
    total_vol = float(trades[trade_volume_col].sum()) if trade_volume_col in trades.columns else 0.0

    turnover = total_value / max(float(nav_series.mean()), 1.0)

    commission = total_value * cfg["commission_rate"]

    if trade_side_col in trades.columns:
        sell_value = float(trades.loc[trades[trade_side_col].str.lower().isin(["sell", "s"]), trade_value_col].sum())
    else:
        sell_value = total_value * 0.5
    stamp_tax = sell_value * cfg["stamp_tax_rate"]

    slippage = total_value * cfg["slippage_bps"] / 10000

    if trade_value_col in trades.columns:
        impact = 0.0
        for tier_name, tier_cfg in cfg["liquidity_tiers"].items():
            mask = trades[trade_value_col] <= tier_cfg["threshold"]
            if tier_name == "low":
                mask = trades[trade_value_col] > cfg["liquidity_tiers"]["medium"]["threshold"]
            tier_value = float(trades.loc[mask, trade_value_col].sum())
            impact += tier_value * cfg["impact_coefficient"] * tier_cfg["impact_multiplier"]
    else:
        impact = total_value * cfg["impact_coefficient"]

    total_cost = commission + stamp_tax + slippage + impact
    avg_nav = float(nav_series.mean())
    cost_as_pct_nav = total_cost / max(avg_nav, 1.0) * 100
    total_return = float((nav_series.iloc[-1] / max(nav_series.iloc[0], 1.0)) - 1)
    cost_as_pct_ret = total_cost / max(abs(total_return) * avg_nav, 1.0) * 100

    return TransactionCostAttribution(
        strategy_name=strategy_name,
        turnover=round(turnover, 4),
        total_cost=round(total_cost, 4),
        impact_cost=round(impact, 4),
        commission=round(commission, 4),
        stamp_tax=round(stamp_tax, 4),
        slippage=round(slippage, 4),
        cost_as_pct_of_return=round(cost_as_pct_ret, 2),
        cost_as_pct_of_nav=round(cost_as_pct_nav, 2),
    )


# ── 日内/隔夜收益拆分 ────────────────────────────────────────────────


class StrategySignalType:
    OVERNIGHT_SIGNAL = "overnight_signal"
    INTRADAY_SIGNAL = "intraday_signal"
    OVERNIGHT_HOLD = "overnight_hold"


@dataclass
class IntradayOvernightSplit:
    strategy_name: str
    total_return: float
    overnight_return: float
    intraday_return: float
    attributed_return: float
    overnight_pct: float
    intraday_pct: float
    signal_type: str = ""


def split_intraday_overnight(
    strategy_name: str,
    daily_returns: pd.Series,
    open_prices: pd.Series,
    close_prices: pd.Series,
    signal_type: str = StrategySignalType.OVERNIGHT_HOLD,
) -> IntradayOvernightSplit:
    """
    将日收益拆分为隔夜收益和日内收益。

    隔夜收益 = (开盘价 / 前收盘价) - 1
    日内收益 = (收盘价 / 开盘价) - 1
    总收益 = (1 + 隔夜) × (1 + 日内) - 1

    根据策略信号类型确定归属收益:
    - overnight_signal: 仅归因日内收益
    - intraday_signal: 仅归因日内收益
    - overnight_hold: 归因总收益
    """
    common = daily_returns.dropna().index.intersection(
        open_prices.index
    ).intersection(close_prices.index)
    if len(common) < 2:
        return IntradayOvernightSplit(
            strategy_name=strategy_name, total_return=0.0,
            overnight_return=0.0, intraday_return=0.0,
            attributed_return=0.0, overnight_pct=0.0, intraday_pct=0.0,
            signal_type=signal_type,
        )

    prev_close = close_prices.shift(1)
    overnight_r = (open_prices / prev_close) - 1
    intraday_r = (close_prices / open_prices) - 1

    overnight_r = overnight_r.loc[common]
    intraday_r = intraday_r.loc[common]
    total_r = (1 + overnight_r) * (1 + intraday_r) - 1

    if signal_type in (StrategySignalType.OVERNIGHT_SIGNAL, StrategySignalType.INTRADAY_SIGNAL):
        attributed_r = intraday_r
    else:
        attributed_r = total_r

    total_mean = float(total_r.mean())
    overnight_mean = float(overnight_r.mean())
    intraday_mean = float(intraday_r.mean())
    attributed_mean = float(attributed_r.mean())

    overnight_pct = abs(overnight_mean) / max(abs(total_mean), 1e-10) * 100
    intraday_pct = abs(intraday_mean) / max(abs(total_mean), 1e-10) * 100

    return IntradayOvernightSplit(
        strategy_name=strategy_name,
        total_return=round(total_mean, 6),
        overnight_return=round(overnight_mean, 6),
        intraday_return=round(intraday_mean, 6),
        attributed_return=round(attributed_mean, 6),
        overnight_pct=round(overnight_pct, 1),
        intraday_pct=round(intraday_pct, 1),
        signal_type=signal_type,
    )


# ── 跨策略重叠归因 (Prorate) ────────────────────────────────────────


def prorate_overlap(
    stock_returns: pd.Series,
    style_exposures: pd.DataFrame,
    strategy_positions: dict[str, pd.Series],
    unique_threshold: float = 0.90,
) -> dict[str, dict]:
    """
    按仓位比例分配重叠持仓的归因。

    原则: 对每只股票, 按各策略持仓市值比例分配收益和风格暴露。
    例外: 如果某策略持仓占比 > unique_threshold, 则全部分配给该策略。

    Args:
        stock_returns: 全市场个股收益 Series (index = stock codes)
        style_exposures: 个股×风格因子暴露矩阵
        strategy_positions: {策略名 -> 该策略持仓市值 Series}

    Returns:
        {策略名 -> {"return_contrib": Series, "style_contrib": DataFrame}}
    """
    if not strategy_positions:
        return {}

    total_position = sum(strategy_positions.values())
    if total_position.sum() == 0:
        return {}

    ratios = {
        name: pos / total_position.replace(0, float("nan"))
        for name, pos in strategy_positions.items()
    }

    for name, ratio in ratios.items():
        mask = ratio > unique_threshold
        ratios[name] = ratio.where(~mask, 1.0)
        for other in ratios:
            if other != name:
                ratios[other] = ratios[other].where(~mask, 0.0)

    results = {}
    for name, ratio in ratios.items():
        results[name] = {
            "return_contrib": stock_returns * ratio,
            "style_contrib": style_exposures.mul(ratio, axis=0),
            "weight": ratio,
        }

    return results
