"""流动性价差估计因子 — Corwin-Schultz / Roll / 零收益比率

覆盖 docs/factors/economic_completeness_audit.md 中标记为 P0 的"流动性价差估计量"
系统性空白。三者都是仅用日频 OHLC/收益即可算的经典买卖价差/流动性代理，
无需 level-2 逐笔数据。

因子:
    - corwin_schultz_spread: Corwin-Schultz(2012) 高低价价差估计
    - roll_spread: Roll(1984) 有效价差（基于日收益自协方差）
    - zero_return_ratio: 零收益天数比率（Lesmond-Ogden-Trzcinka 流动性代理）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register(
    "corwin_schultz_spread",
    aliases=["CORWIN_SCHULTZ_SPREAD", "高低价价差", "cs_spread"],
)
class CorwinSchultzSpreadFactor(FactorBase):
    """Corwin-Schultz(2012) 高低价买卖价差估计。"""

    name = "corwin_schultz_spread"
    category = "liquidity"
    description = "Corwin-Schultz(2012) 高低价买卖价差估计（越大越不流动）"
    min_history = 20
    detail = (
        "数据来源：get_stock_daily(high, low)\n"
        "构造/计算方法（Corwin & Schultz 2012）：\n"
        "1. β = E[ (ln(H_t/L_t))² + (ln(H_{t+1}/L_{t+1}))² ]（相邻两日，取2日均值）\n"
        "2. γ = (ln(H_{t,t+1}^max / L_{t,t+1}^min))²（两日合并的高低）\n"
        "3. α = (√(2β)-√β)/(3-2√2) - √(γ/(3-2√2))\n"
        "4. Spread = 2(e^α-1)/(1+e^α)，负值截断为0；对S取20日均值平滑\n"
        "经济含义：用日内高低价隐含的价差估计流动性成本，价差越大流动性越差、"
        "预期流动性溢价越高\n"
        "缺失处理：high/low缺失或不足时返回NaN；负价差按原文截断为0；截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch, adjust="qfq"
        )
        if df.empty or "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        hl = np.log((high / low).clip(lower=1e-10)) ** 2
        beta = hl + hl.shift(1)  # (ln H/L)_t² + (ln H/L)_{t-1}²
        high2 = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
        low2 = pd.concat([low, low.shift(1)], axis=1).min(axis=1)
        gamma = np.log((high2 / low2).clip(lower=1e-10)) ** 2

        k = 3 - 2 * np.sqrt(2)
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        spread = spread.clip(lower=0)
        result = spread.rolling(window=20).mean()
        return _trim_result(result, count)


@FactorRegistry.register("roll_spread", aliases=["ROLL_SPREAD", "Roll价差"])
class RollSpreadFactor(FactorBase):
    """Roll(1984) 有效价差 — 基于日收益一阶自协方差。"""

    name = "roll_spread"
    category = "liquidity"
    description = "Roll(1984) 有效价差估计（基于日收益负自协方差，越大越不流动）"
    min_history = 20
    detail = (
        "数据来源：get_stock_daily(close)\n"
        "构造/计算方法（Roll 1984）：\n"
        "在20日滚动窗口内计算日收益的一阶自协方差 c1 = Cov(Δp_t, Δp_{t-1})；\n"
        "Roll价差 = 2·√(-c1)（仅当 c1<0 时有定义，c1≥0 时按惯例置0）\n"
        "经济含义：买卖价差导致成交价在买价/卖价间跳动，使收益产生负自相关；"
        "负自协方差幅度越大，隐含价差越大、流动性越差\n"
        "缺失处理：窗口内自协方差≥0（约50%情形，Roll模型已知局限）时置0；"
        "close缺失时返回NaN；截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        ret = df["close"].astype(float).pct_change(fill_method=None)
        autocov = ret.rolling(window=20, min_periods=10).cov(ret.shift(1))
        result = 2.0 * np.sqrt((-autocov).clip(lower=0.0))
        return _trim_result(result, count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.data.context import DataSourceContext

        ds = self.data_source or DataSourceContext.get_data_source()
        close = None
        if ds is not None and hasattr(ds, "get_market_panels"):
            try:
                mp = ds.get_market_panels(start=start_date, end=end_date, columns=["close"])
                if isinstance(mp, dict) and mp.get("close") is not None and not mp["close"].empty:
                    close = mp["close"]
            except Exception:
                close = None
        if close is not None and not close.empty:
            avail = [s for s in symbols if s in close.columns]
            if avail:
                ret = close[avail].astype(float).pct_change(fill_method=None)
                autocov = ret.rolling(window=20, min_periods=10).cov(ret.shift(1))
                out = 2.0 * np.sqrt((-autocov).clip(lower=0.0))
                if start_date:
                    out = out.loc[out.index >= pd.Timestamp(start_date)]
                if end_date:
                    out = out.loc[out.index <= pd.Timestamp(end_date)]
                return out
        return super().compute_batch(
            symbols, end_date=end_date, serial=serial, start_date=start_date, _ctx=_ctx, **kwargs
        )


@FactorRegistry.register(
    "zero_return_ratio", aliases=["ZERO_RETURN_RATIO", "零收益比率", "lot_proxy"]
)
class ZeroReturnRatioFactor(FactorBase):
    """零收益天数比率（Lesmond-Ogden-Trzcinka 流动性代理）。"""

    name = "zero_return_ratio"
    category = "liquidity"
    description = "零收益天数比率（LOT 流动性代理，越高越不流动）"
    min_history = 20
    detail = (
        "数据来源：get_stock_daily(close)\n"
        "构造/计算方法（Lesmond-Ogden-Trzcinka 1999 的零收益代理）：\n"
        "过去N=20日中日收益率≈0（|r|<1e-6）的天数占比\n"
        "经济含义：交易成本高时，信息不足以推动价格越过成本，形成零收益日；"
        "零收益比率越高，隐含交易成本越高、流动性越差\n"
        "缺失处理：close缺失或不足20日时返回NaN；停牌日（收益NaN）不计入分母；"
        "截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        ret = df["close"].astype(float).pct_change(fill_method=None)
        is_zero = (ret.abs() < 1e-6).astype(float)
        is_zero[ret.isna()] = np.nan  # 停牌/首日不计入
        result = safe_divide(
            is_zero.rolling(window=20, min_periods=10).sum(),
            ret.notna().rolling(window=20, min_periods=10).sum(),
        )
        return _trim_result(result, count)
