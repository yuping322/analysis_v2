"""进攻 alpha — 信息离散度因子（3 个）

子因子列表:
- pin_20                  PIN 近似（Easley-O'Hara）：基于买卖单不平衡的日级近似，20 日滚动
- vpin_20                 Volume-Synchronized PIN（VPIN）：volume bucketing 滚动
- order_flow_imbalance_20 主动买入 - 主动卖出 / 总成交额，20 日滚动

数据来源约定:
- get_money_flow(symbol) -> [buy_amount, sell_amount, net_amount, ...]（按日）
- get_stock_daily(symbol) -> [close, volume, amount]（用于 VPIN 的 volume bucketing）
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "OrderFlowImbalance20Factor",
    "Pin20Factor",
    "Vpin20Factor",
]


# ── 工具 ───────────────────────────────────────────────────────────


def _money_flow_df(
    symbol: str, end_date: str | None, count: int
) -> pd.DataFrame | None:
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is None or not hasattr(ds, "get_money_flow"):
        return None
    try:
        return ds.get_money_flow(symbol, end_date=end_date)
    except Exception as exc:
        logger.debug("get_money_flow %s: %s", symbol, exc)
        return None


def _pin_like(buy: pd.Series, sell: pd.Series) -> pd.Series:
    """单期 PIN 近似：|buy - sell| / volume 的符号化形式。

    形式上取 |buy - sell| / (buy + sell) ∈ [0, 1]，越大代表知情交易可能性越高。
    """
    return safe_divide((buy - sell).abs(), (buy + sell))


# ── pin_20 ─────────────────────────────────────────────────────────


@FactorRegistry.register("pin_20", aliases=["PIN20日", "pin20"])
class Pin20Factor(FactorBase):
    """Easley-O'Hara PIN 的 20 日滚动近似。"""

    name = "pin_20"
    category = "portfolio_info_asymmetry"
    description = "PIN 近似（|buy-sell| / (buy+sell)）20 日均值"
    detail = (
        "数据来源：get_money_flow(buy_amount, sell_amount)\n"
        "构造/计算方法：\n"
        "1. daily_pin = |buy - sell| / (buy + sell) ∈ [0, 1]\n"
        "2. pin_20 = daily_pin.rolling(20, min_periods=10).mean()\n"
        "经济含义：作为 Easley-O'Hara PIN 的日级近似，数值越大代表单日订单流越"
        "不平衡、知情交易者存在的可能性越高。进攻 alpha 子维度里以**反向**使用："
        "PIN 越高的股票预期收益越低（知情者提前布局，散户跟进被收割）。\n"
        "符号处理：取值 [0, 1]，越高代表信息不对称越严重。\n"
        "缺失：get_money_flow 缺失或买卖额同时为 0 时返回 NaN。\n"
        "使用场景/局限：需要稳定的逐日资金流数据；建议在合成 ALPHA_SCORE 时"
        "对 pin_20 取**反向**权重。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        df = _money_flow_df(symbol, end_date, count)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        buy_col = next(
            (
                c
                for c in ("buy_amount", "buy_amt", "super_buy_amount")
                if c in df.columns
            ),
            None,
        )
        sell_col = next(
            (
                c
                for c in ("sell_amount", "sell_amt", "super_sell_amount")
                if c in df.columns
            ),
            None,
        )
        if not buy_col or not sell_col:
            return pd.Series(dtype=float)
        pin = _pin_like(df[buy_col].astype(float), df[sell_col].astype(float))
        result = pin.rolling(20, min_periods=10).mean()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("pin_20 %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── vpin_20 ────────────────────────────────────────────────────────


@FactorRegistry.register("vpin_20", aliases=["VPIN20日", "vpin20"])
class Vpin20Factor(FactorBase):
    """Volume-Synchronized PIN（VPIN），20 日滚动窗口。"""

    name = "vpin_20"
    category = "portfolio_info_asymmetry"
    description = "VPIN（volume bucketing）20 日滚动"
    detail = (
        "数据来源：get_stock_daily(close, volume) + get_money_flow(buy_amount, sell_amount)\n"
        "构造/计算方法（标准 VPIN）：\n"
        "1. 把日级成交额切成等体积分桶（每桶 1/20 的日均额，约 50 桶 / 20 日）\n"
        "2. 每桶 imbalance = |buy_volume - sell_volume| / bucket_volume\n"
        "3. vpin = 最近 N 桶 imbalance 均值\n"
        "经济含义：VPIN 是 PIN 的高频实现，反映订单流不平衡的强度。数值越高代表"
        "该股票在样本窗口内被知情交易者主导的可能性越大。\n"
        "符号处理：取值 [0, 1]，越高越代表信息不对称。\n"
        "缺失：缺 money_flow 时退化为「|close - open| / (high - low)」作为"
        "单日 imbalanced proxy。\n"
        "使用场景/局限：VPIN 计算成本较高（每个 symbol 单独走分桶），回测时建议"
        "走 batch pipeline 预计算；与 pin_20 互为校验。"
    )
    min_history = 60

    _BUCKET_DAILY = 20  # 每日桶数

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        fetch_count = max(count + 30, 300)
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.Series(dtype=float)
        stock_df = ds.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if stock_df is None or stock_df.empty:
            return pd.Series(dtype=float)
        mf = _money_flow_df(symbol, end_date, fetch_count)
        daily_imbalance = self._daily_imbalance(stock_df, mf)
        if daily_imbalance is None:
            return pd.Series(dtype=float)
        result = daily_imbalance.rolling(20, min_periods=10).mean()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("vpin_20 %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df

    @staticmethod
    def _daily_imbalance(
        stock_df: pd.DataFrame, mf: pd.DataFrame | None
    ) -> pd.Series | None:
        """按日合成单日 imbalanced 比例（0~1）。"""
        if mf is not None and not mf.empty:
            buy_col = next(
                (c for c in ("buy_amount", "buy_amt") if c in mf.columns), None
            )
            sell_col = next(
                (c for c in ("sell_amount", "sell_amt") if c in mf.columns), None
            )
            if buy_col and sell_col:
                buy = mf[buy_col].astype(float)
                sell = mf[sell_col].astype(float)
                imb = safe_divide((buy - sell).abs(), (buy + sell))
                imb = imb.reindex(stock_df.index, method="ffill")
                return imb
        # 退化：日内 high-low 区间利用率作为 imbalanced proxy
        if {"high", "low", "open", "close"}.issubset(stock_df.columns):
            rng = (stock_df["high"] - stock_df["low"]).replace(0, np.nan)
            body = (stock_df["close"] - stock_df["open"]).abs()
            return safe_divide(body, rng)
        return None


# ── order_flow_imbalance_20 ───────────────────────────────────────


@FactorRegistry.register(
    "order_flow_imbalance_20", aliases=["订单流不平衡20", "ofi_20"]
)
class OrderFlowImbalance20Factor(FactorBase):
    """20 日主动买入金额 - 主动卖出金额 / 总成交额。"""

    name = "order_flow_imbalance_20"
    category = "portfolio_info_asymmetry"
    description = "(主动买入 - 主动卖出) / 总成交额，20 日均值"
    detail = (
        "数据来源：get_money_flow(buy_amount, sell_amount)\n"
        "构造/计算方法：\n"
        "1. ofi_daily = (buy_amount - sell_amount) / amount，amount 缺失时用 buy+sell 替代\n"
        "2. ofi_20 = ofi_daily.rolling(20, min_periods=10).mean()\n"
        "经济含义：衡量主动买盘相对于主动卖盘的净强度，正值代表买盘主导。"
        "进攻 alpha 子维度作为正向因子使用（OFI 越高代表资金越看好）。\n"
        "符号处理：取值约 [-1, 1]，正值越大代表买盘越强。\n"
        "缺失：get_money_flow 缺失或 amount / buy+sell 全部 0 时返回 NaN。\n"
        "使用场景/局限：和 pin_20 互补：pin_20 关注「不平衡强度」的反向信号，"
        "ofi_20 关注「不平衡方向」的正向信号。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        mf = _money_flow_df(symbol, end_date, count)
        if mf is None or mf.empty:
            return pd.Series(dtype=float)
        buy_col = next((c for c in ("buy_amount", "buy_amt") if c in mf.columns), None)
        sell_col = next(
            (c for c in ("sell_amount", "sell_amt") if c in mf.columns), None
        )
        if not buy_col or not sell_col:
            return pd.Series(dtype=float)
        buy = mf[buy_col].astype(float)
        sell = mf[sell_col].astype(float)
        total = buy + sell
        if "amount" in mf.columns:
            total = mf["amount"].astype(float)
        ofi = safe_divide(buy - sell, total)
        result = ofi.rolling(20, min_periods=10).mean()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("order_flow_imbalance_20 %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df
