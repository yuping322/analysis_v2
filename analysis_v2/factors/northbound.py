"""
北向资金因子模块

包含以下因子：
    - north_net_inflow: 北向资金净流入（持仓量日差分）
    - north_flow_ratio: 北向资金流向比率（估计净买入/总敞口）
    - north_momentum: 北向资金动量因子（20日持仓变化率）
    - north_stock_flow: 个股北向资金流向（持股市值日差分）

注意：akshare 北向资金数据(stock_hsgt_individual_em)自2024-08-16起停更，
如需最新数据需使用 jk2bt 或其他商业数据源。

用法：
    from analysis_v2.factors import compute_factor
    result = compute_factor("north_net_inflow", "000001.XSHE")
"""

from __future__ import annotations

import numpy as np

from ..factor_batch._group_rolling import pct_change, shift
from .base import Factor, FactorRegistry


# ── north_net_inflow ──────────────────────────────────────────────────


@FactorRegistry.register("north_net_inflow", aliases=["NORTH_NET_INFLOW"])
class NorthNetInflowFactor(Factor):
    """北向资金净流入因子。

    数据源: sentiment holdings cube (hold_shares)。
    """

    name = "north_net_inflow"
    category = "northbound"
    description = "北向资金净流入"
    detail = (
        "数据来源：sentiment holdings cube (sentiment_hold_shares)\n"
        "构造/计算方法：持仓量的一阶差分 diff()\n"
        "经济含义：反映北向资金对个股的每日净买卖方向与规模\n"
        "符号处理/解读：正值=净买入，负值=净卖出；单位为股\n"
        "缺失处理：空数据或缺少字段时返回 NaN\n"
        "使用场景/局限：无法区分资金流动与公司行为(送股/拆股)导致的持仓变化"
    )
    inputs = {"hold_shares": ("sentiment", "sentiment_hold_shares", "holdings")}

    def evaluate(self, ctx):
        h = ctx["hold_shares"]
        gl = ctx.group_labels
        prev = shift(h, gl, 1).values
        result = h - prev
        result[0::len(np.unique(gl))] = np.nan
        return result.astype(np.float32)


# ── north_flow_ratio ─────────────────────────────────────────────────


@FactorRegistry.register("north_flow_ratio", aliases=["NORTH_FLOW_RATIO"])
class NorthFlowRatioFactor(Factor):
    """北向资金流向比率因子。

    数据源: sentiment holdings cube (hold_amount, hold_shares) + OHLCV (close)。
    """

    name = "north_flow_ratio"
    category = "northbound"
    description = "北向资金流向比率 = (buy - sell) / (buy + sell)"
    detail = (
        "数据来源：sentiment holdings (hold_amount, hold_shares) + OHLCV 日线(close)\n"
        "构造/计算方法：持仓变化量 x 收盘价 = 估计净买入额；分母 = 持仓市值绝对值 + 净买入绝对值\n"
        "经济含义：衡量北向资金交易方向的相对强度，消除规模影响\n"
        "符号处理/解读：取值范围[-1, 1]，正值偏向买入、负值偏向卖出；绝对值越大方向越明确\n"
        "缺失处理：分母为零时返回 NaN；行情数据缺失时返回 NaN\n"
        "使用场景/局限：净买入为估计值(非逐笔数据)，精度受限于日频与收盘价近似"
    )
    inputs = {
        "hold_shares": ("sentiment", "sentiment_hold_shares", "holdings"),
        "hold_amount": ("sentiment", "sentiment_hold_amount", "holdings"),
        "close": ("ohlcv", "close", "qfq"),
    }

    def evaluate(self, ctx):
        gl = ctx.group_labels
        net_buy = (
            ctx["hold_shares"] - shift(ctx["hold_shares"], gl, 1).values
        ) * ctx["close"]
        denom = np.abs(ctx["hold_amount"]) + np.abs(net_buy)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = net_buy / denom
        return np.where(np.isfinite(ratio), ratio, np.nan).astype(np.float32)


# ── north_momentum ────────────────────────────────────────────────────


@FactorRegistry.register("north_momentum", aliases=["NORTH_MOMENTUM"])
class NorthMomentumFactor(Factor):
    """北向资金动量因子。

    数据源: sentiment holdings cube (hold_shares)。
    """

    name = "north_momentum"
    category = "northbound"
    description = "北向资金动量因子（20日）"
    detail = (
        "数据来源：sentiment holdings cube (sentiment_hold_shares)\n"
        "构造/计算方法：持仓量的20日变化率 pct_change(periods=20)\n"
        "经济含义：衡量北向资金持仓趋势的持续性，反映中期资金态度\n"
        "符号处理/解读：正值=近20日持仓增长，负值=近20日持仓下降；值为百分比变化\n"
        "缺失处理：空数据或缺少字段时返回 NaN\n"
        "使用场景/局限：窗口期固定20日，对短期拐点不敏感；同受公司行为影响"
    )
    inputs = {"hold_shares": ("sentiment", "sentiment_hold_shares", "holdings")}

    def evaluate(self, ctx):
        return pct_change(ctx["hold_shares"], ctx.group_labels, 20).values.astype(
            np.float32
        )


# ── north_stock_flow ──────────────────────────────────────────────────


@FactorRegistry.register("north_stock_flow", aliases=["NORTH_STOCK_FLOW"])
class NorthStockFlowFactor(Factor):
    """个股北向资金流向因子。

    数据源: sentiment holdings cube (hold_amount)。
    """

    name = "north_stock_flow"
    category = "northbound"
    description = "个股北向资金流向（持股市值变化）"
    detail = (
        "数据来源：sentiment holdings cube (sentiment_hold_amount)\n"
        "构造/计算方法：持仓市值的一阶差分 diff()\n"
        "经济含义：北向资金持股市值每日净变化，综合反映价格变动和持股变动\n"
        "符号处理/解读：正值=持股市值增加，负值=持股市值减少；单位为元\n"
        "缺失处理：空数据或缺少字段时返回 NaN\n"
        "使用场景/局限：持股市值变化同时包含股价涨跌因素，不能单纯反映资金净流向"
    )
    inputs = {"hold_amount": ("sentiment", "sentiment_hold_amount", "holdings")}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        prev = shift(ctx["hold_amount"], gl, 1).values
        result = ctx["hold_amount"] - prev
        result[0::len(np.unique(gl))] = np.nan
        return result.astype(np.float32)
