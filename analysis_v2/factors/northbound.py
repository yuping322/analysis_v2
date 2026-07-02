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
import pandas as pd

from ..core.config import DEFAULT_COUNT
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

STALE_DATA_DATE = pd.Timestamp("2024-08-16")


def _check_data_freshness(df: pd.DataFrame, factor_name: str) -> None:
    """检查数据是否过时并在需要时发出警告"""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return
    latest_date = df.index.max()
    if latest_date <= STALE_DATA_DATE:
        import warnings

        warnings.warn(
            f"{factor_name}: 北向资金数据已停更于 {STALE_DATA_DATE.date()}，"
            f"最新数据日期为 {latest_date.date()}。如需最新数据，请使用 jk2bt 或其他商业数据源。",
            UserWarning,
            stacklevel=4,
        )


@FactorRegistry.register("north_net_inflow", aliases=["NORTH_NET_INFLOW"])
class NorthNetInflowFactor(FactorBase):
    name = "north_net_inflow"
    category = "northbound"
    description = "北向资金净流入"
    detail = (
        "数据来源：akshare 北向资金个股持仓(stock_hsgt_individual_em)，字段 hold_shares\n"
        "构造/计算方法：持仓量(hold_shares)的一阶差分 diff()\n"
        "经济含义：反映北向资金对个股的每日净买卖方向与规模\n"
        "符号处理/解读：正值=净买入，负值=净卖出；单位为股\n"
        "缺失处理：空数据或缺少 hold_shares 列时返回空 Series；数据过时(2024-08-16后)发出 UserWarning\n"
        "使用场景/局限：无法区分资金流动与公司行为(送股/拆股)导致的持仓变化；akshare 数据源已停更"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if df.empty or "hold_shares" not in df.columns:
            return pd.Series(dtype=float)

        _check_data_freshness(df, "north_net_inflow")

        result = df["hold_shares"].astype(float).diff()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_broadcast=True,
            **kwargs,
        )
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        hold_shares = ctx.bcast("north_hold_shares")
        result = hold_shares - _rshift(hold_shares, ctx.gl, 1)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("north_flow_ratio", aliases=["NORTH_FLOW_RATIO"])
class NorthFlowRatioFactor(FactorBase):
    name = "north_flow_ratio"
    category = "northbound"
    description = "北向资金流向比率 = (buy - sell) / (buy + sell)"
    detail = (
        "数据来源：akshare 北向资金个股持仓 + OHLCV 日线行情(前复权)\n"
        "构造/计算方法：持仓变化量 × 收盘价 = 估计净买入额；分母 = 持仓市值绝对值 + 净买入绝对值\n"
        "经济含义：衡量北向资金交易方向的相对强度，消除规模影响\n"
        "符号处理/解读：取值范围[-1, 1]，正值偏向买入、负值偏向卖出；绝对值越大方向越明确\n"
        "缺失处理：分母为零时返回 NaN；行情数据缺失时返回空 Series；数据过时发出警告\n"
        "使用场景/局限：净买入为估计值(非逐笔数据)，精度受限于日频与收盘价近似；需要行情数据对齐持仓日期"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        north_df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if north_df.empty:
            return pd.Series(dtype=float)

        _check_data_freshness(north_df, "north_flow_ratio")

        if "hold_amount" in north_df.columns and "hold_shares" in north_df.columns:
            hold_amount = north_df["hold_amount"].astype(float)
            hold_shares = north_df["hold_shares"].astype(float)

            ohlcv_count = count + 20 if count else DEFAULT_COUNT
            # FIX: Use north_df's max date as end_date for OHLCV to ensure date overlap
            # When end_date is None, get_stock_daily returns current data (2026) which
            # doesn't overlap with north_df (2017-2024), causing all NaN values
            ohlcv_end_date = end_date or north_df.index.max()
            ohlcv_df = self.data_source.get_stock_daily(
                symbol, end_date=ohlcv_end_date, count=ohlcv_count, adjust="qfq"
            )
            if ohlcv_df.empty:
                return pd.Series(dtype=float)

            # Use ffill to carry forward the most recent known close price
            close = ohlcv_df["close"].reindex(north_df.index, method="ffill")
            net_buy_estimate = hold_shares.diff() * close
            denominator = hold_amount.abs() + net_buy_estimate.abs()
            denominator = denominator.replace(0, np.nan)
            result = net_buy_estimate / denominator.replace(0, np.nan)
        else:
            result = pd.Series(np.nan, index=north_df.index)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_broadcast=True,
            **kwargs,
        )
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        hold_shares = ctx.bcast("north_hold_shares")
        hold_amount = ctx.bcast("north_hold_amount")
        hold_shares_diff = hold_shares - _rshift(hold_shares, ctx.gl, 1)
        net_buy_estimate = hold_shares_diff * ctx.close
        denominator = np.abs(hold_amount) + np.abs(net_buy_estimate)
        denominator = np.where(denominator == 0, np.nan, denominator)
        result = np.where(denominator != 0, net_buy_estimate / denominator, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("north_momentum", aliases=["NORTH_MOMENTUM"])
class NorthMomentumFactor(FactorBase):
    name = "north_momentum"
    category = "northbound"
    description = "北向资金动量因子（20日）"
    detail = (
        "数据来源：akshare 北向资金个股持仓(stock_hsgt_individual_em)，字段 hold_shares\n"
        "构造/计算方法：持仓量的20日变化率 pct_change(periods=20)\n"
        "经济含义：衡量北向资金持仓趋势的持续性，反映中期资金态度\n"
        "符号处理/解读：正值=近20日持仓增长，负值=近20日持仓下降；值为百分比变化\n"
        "缺失处理：空数据或缺少 hold_shares 列时返回空 Series；数据过时发出警告\n"
        "使用场景/局限：窗口期固定20日，对短期拐点不敏感；同受公司行为影响"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if df.empty or "hold_shares" not in df.columns:
            return pd.Series(dtype=float)

        _check_data_freshness(df, "north_momentum")

        holds = df["hold_shares"].astype(float)
        result = holds.pct_change(periods=20)
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_broadcast=True,
            **kwargs,
        )
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        hold_shares = ctx.bcast("north_hold_shares")
        prev_hold = _rshift(hold_shares, ctx.gl, 20)
        result = np.where(prev_hold != 0, hold_shares / prev_hold - 1, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("north_stock_flow", aliases=["NORTH_STOCK_FLOW"])
class NorthStockFlowFactor(FactorBase):
    name = "north_stock_flow"
    category = "northbound"
    description = "个股北向资金流向（持股市值变化）"
    detail = (
        "数据来源：akshare 北向资金个股持仓(stock_hsgt_individual_em)，字段 hold_amount\n"
        "构造/计算方法：持仓市值(hold_amount)的一阶差分 diff()\n"
        "经济含义：北向资金持股市值每日净变化，综合反映价格变动和持股变动\n"
        "符号处理/解读：正值=持股市值增加，负值=持股市值减少；单位为元\n"
        "缺失处理：空数据或缺少 hold_amount 列时返回空 Series；数据过时发出警告\n"
        "使用场景/局限：持股市值变化同时包含股价涨跌因素，不能单纯反映资金净流向"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if df.empty or "hold_amount" not in df.columns:
            return pd.Series(dtype=float)

        _check_data_freshness(df, "north_stock_flow")

        result = df["hold_amount"].astype(float).diff()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_broadcast=True,
            **kwargs,
        )
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        hold_amount = ctx.bcast("north_hold_amount")
        result = hold_amount - _rshift(hold_amount, ctx.gl, 1)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
