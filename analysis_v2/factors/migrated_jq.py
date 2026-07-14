"""迁移自 JQ 策略的派生因子。

这些因子原本在 ``ml/platform/components/strategy/migrated_jq_strategies.py``
中以"派生因子"的形式描述（注释里写公式但不落地为 FactorRegistry 注册项）。
本模块把它们实现为正式注册的因子，供 FactorCache / FactorBatchEngine 缓存。

包含因子：
    - computed_rev5       : -close.pct_change(5)               (5日价格反转)
    - computed_davol      : volume / volume.rolling(20).mean()  (量比 5/20 简化为当日/MA20)
    - meta_value          : -rank(pb_ratio)                     (PB 倒序，低 PB = 高值)
    - neg_amount_ratio    : -amount_ratio                       (低换手代理)
    - raw_money_flow_large_net_inflow_lag0 : large_net_inflow.shift(1) (大单净流入滞后1日)

设计说明：
- 所有因子均使用 ``self.data_source.get_stock_daily`` 拉前复权日K线，与
  ``technical.py`` / ``momentum.py`` 保持一致的数据获取模式。
- ``compute_batch`` 走 ``_vectorize.py`` 的 wide-panel 路径，以兼容
  factor_batch 批量计算。
- 命名保留原始字符串（含下划线与 lag0 后缀），以便 ``migrated_jq_strategies``
  的策略字典无需修改即可命中。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.indicators.kernels.group_rolling import (
    pct_change as _rpct,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_mean as _rm,
)

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

# ═══════════════════════════════════════════════════════════════════════════
# 1. computed_rev5 — 5日价格反转
# ═══════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "computed_rev5",
    aliases=["COMPUTED_REV5", "rev5_computed"],
)
class ComputedRev5Factor(FactorBase):
    name = "computed_rev5"
    category = "momentum"
    description = "5日价格反转: -close.pct_change(5)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线 close 列\n"
        "构造/计算方法：\n"
        "1. ret_5d = close.pct_change(5)\n"
        "2. computed_rev5 = -ret_5d\n"
        "经济含义：负的5日收益率，反映短期反转强度；高值表示近5日下跌幅度大，反弹潜力高\n"
        "符号处理/解读：值越大表示近5日跌幅越深（适合反向选择）\n"
        "缺失处理：窗口不足5日返回 NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：短期反转策略，与动量因子组合使用；不适合单边趋势市场\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = -df["close"].pct_change(5)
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
            _ctx, symbols, end_date, start_date, self.data_source, 5, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = -_rpct(ctx.close, ctx.gl, 5).to_numpy(dtype=np.float32)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════
# 2. computed_davol — 量比 (当日成交量 / 20日成交量均值)
# ═══════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "computed_davol",
    aliases=["COMPUTED_DAVOL", "davol_computed"],
)
class ComputedDavolFactor(FactorBase):
    name = "computed_davol"
    category = "volume"
    description = "量比: volume / volume.MA(20)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线 volume 列\n"
        "构造/计算方法：\n"
        "1. vol_ma20 = volume.rolling(20).mean()\n"
        "2. computed_davol = volume / vol_ma20\n"
        "经济含义：当日成交量相对过去20日平均成交量的比值，反映短期成交活跃度\n"
        "符号处理/解读：>1 表示放量，<1 表示缩量；与价格结合判断量价关系\n"
        "缺失处理：窗口不足20日返回 NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：短期活跃度判断，常用于资金流策略;对停牌/异常时段敏感\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vol = df["volume"].astype(float)
        vol_ma20 = vol.rolling(20).mean()
        result = vol / vol_ma20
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
            _ctx, symbols, end_date, start_date, self.data_source, 20, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        vol = ctx.volume.astype(np.float32)
        vol_ma20 = _rm(vol, ctx.gl, 20, 2).to_numpy(dtype=np.float32)
        result = np.where(vol_ma20 != 0, vol / vol_ma20, np.nan).astype(np.float32)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════
# 3. meta_value — PB 倒序价值代理 (-rank(pb_ratio))
# ═══════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "meta_value",
    aliases=["META_VALUE", "migrated_meta_value"],
)
class MetaValueFactor(FactorBase):
    name = "meta_value"
    category = "valuation"
    description = "迁移JQ价值代理: -rank(pb_ratio) (低PB=高值)"
    detail = (
        "数据来源：从 self.data_source.get_valuation 获取 pb_ratio 列\n"
        "构造/计算方法：\n"
        "1. pb = pb_ratio (估值面板)\n"
        "2. meta_value = -rank(pb) (按截面升序排名后取负;低PB → 高值)\n"
        "经济含义：低PB股票获得高因子值,经典价值因子方向\n"
        "符号处理/解读：值越大表示PB越低,价值属性越强\n"
        "缺失处理：估值数据缺失时返回空 Series;截面不足5只时返回 NaN\n"
        "使用场景/局限:迁移自JQ quality_value_buffett_csi500策略,作为价值代理;\n"
        "               与PB因子高度共线性,不应与 pb_ratio 同仓使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty or "pb_ratio" not in df.columns:
            return pd.Series(dtype=float)
        pb = df["pb_ratio"].astype(float)
        if end_date:
            pb = pb[pb.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            pb = pb.tail(count)
        # 单标的 compute 时返回 -pb (无法做截面 rank,留给 batch 路径处理)
        return -pb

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
            include_valuation=True,
            **kwargs,
        )
        pb = ctx.val("pb_ratio")
        if pb is None or len(pb) == 0 or np.all(np.isnan(pb)):
            return pd.DataFrame()
        daily = ctx.daily
        pb_series = pd.Series(pb, index=daily.index)
        gl = pd.factorize(daily["symbol"].values, sort=False)[0]
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        result = np.full(len(pb_series), np.nan, dtype=np.float32)
        for g in range(ng):
            mask = gl == g
            sub = pb_series[mask]
            if len(sub) < 5:
                continue
            ranks = sub.rank(pct=True, ascending=True)
            result[mask] = -ranks.values
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════
# 4. neg_amount_ratio — 低换手代理 (-amount_ratio)
# ═══════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "neg_amount_ratio",
    aliases=["NEG_AMOUNT_RATIO", "migrated_neg_amount_ratio"],
)
class NegAmountRatioFactor(FactorBase):
    name = "neg_amount_ratio"
    category = "technical"
    description = "迁移JQ低换手代理: -amount_ratio"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取日K线 amount/volume\n"
        "构造/计算方法：\n"
        "1. ratio = amount / amount.rolling(5).mean()  (复用已注册的 amount_ratio 逻辑)\n"
        "2. neg_amount_ratio = -ratio\n"
        "经济含义：负的成交额比率,低换手股票获得高因子值\n"
        "符号处理/解读：值越大表示成交越冷清,适合低换手反转策略\n"
        "缺失处理：窗口不足5日返回 NaN,整体缺失返回空 float Series\n"
        "使用场景/局限:迁移自JQ v8_s2_multi_alpha策略;与 amount_ratio 完全共线,仅为符号约定\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        col = "amount" if "amount" in df.columns else "volume"
        series = df[col].astype(float)
        ratio = series / series.rolling(5).mean()
        return _trim_result(-ratio, count)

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
            _ctx, symbols, end_date, start_date, self.data_source, 5, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        amt = ctx.amount if ctx.amount is not None else ctx.volume
        amt = amt.astype(np.float32)
        amt_ma5 = _rm(amt, ctx.gl, 5, 2).to_numpy(dtype=np.float32)
        result = np.where(amt_ma5 != 0, -amt / amt_ma5, np.nan).astype(np.float32)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════
# 5. raw_money_flow_large_net_inflow_lag0 — 大单净流入滞后1日
# ═══════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "raw_money_flow_large_net_inflow_lag0",
    aliases=["RAW_MONEY_FLOW_LARGE_NET_INFLOW_LAG0", "migrated_raw_money_flow_large"],
)
class RawMoneyFlowLargeNetInflowLag0Factor(FactorBase):
    name = "raw_money_flow_large_net_inflow_lag0"
    category = "fund_flow"
    description = "迁移JQ大单净流入代理: large_net_inflow.shift(1)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取日K线 large_net_inflow 列\n"
        "构造/计算方法：\n"
        "1. flow = large_net_inflow (大单净流入金额,元)\n"
        "2. raw_money_flow_large_net_inflow_lag0 = flow.shift(1)  (滞后1日,避免前视偏差)\n"
        "经济含义:前一日的大单资金净流入,反映机构资金动向;lag0=已对齐到昨日(策略可用) \n"
        "符号处理/解读:正值表示大单净流入,负值表示净流出;绝对值反映资金规模\n"
        "缺失处理:大单数据缺失或首日返回 NaN,整体缺失返回空 float Series\n"
        "使用场景/局限:迁移自JQ money_flow_dominant_csi1000策略的north_flow代理;\n"
        "               需 eastmoney/akshare 资金流数据源,部分小盘股可能缺失\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 120) if count else 120
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty or "large_net_inflow" not in df.columns:
            return pd.Series(dtype=float)
        flow = df["large_net_inflow"].astype(float)
        result = flow.shift(1)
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
            _ctx, symbols, end_date, start_date, self.data_source, 5, **kwargs
        )
        if ctx.daily.empty or "large_net_inflow" not in ctx.daily.columns:
            return pd.DataFrame()
        flow = ctx.daily["large_net_inflow"].astype(float)
        result = flow.shift(1)
        return vec_to_wide(
            result.to_numpy(), ctx, symbols, start_date, self.name, **kwargs
        )


__all__ = [
    "ComputedDavolFactor",
    "ComputedRev5Factor",
    "MetaValueFactor",
    "NegAmountRatioFactor",
    "RawMoneyFlowLargeNetInflowLag0Factor",
]
