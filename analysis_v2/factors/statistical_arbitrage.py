"""
统计套利因子 — 独立 alpha 来源

跨市场/跨资产的价差和比价信号，与股票 beta 正交。
因子值广播到全部 stock symbol。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorRegistry
from .macro_base import MacroFactorBase

logger = logging.getLogger(__name__)


def _read_series(df: pd.DataFrame | None, column: str) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if column in df.columns:
        if "date" in df.columns:
            return df.set_index("date")[column].sort_index()
        return df[column].sort_index()
    if "indicator" in df.columns and "value" in df.columns:
        return df.set_index("date")["value"].sort_index()
    return pd.Series(dtype=float)


@FactorRegistry.register(
    "ah_premium_spread",
    aliases=["AH溢价差", "ah_premium"],
)
class AHPremiumSpreadFactor(MacroFactorBase):
    """A-H 股溢价率因子：全市场平均 AH 溢价率

    AH 溢价率= A 股价格 / H 股价格 - 1（经汇率调整）。
    溢价率高= A 股相对 H 股贵=有回调压力。
    溢价率本身独立于股票 beta，反映跨市场资金流动。
    """

    name = "ah_premium_spread"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "全市场平均 AH 溢价率"
    detail = (
        "数据来源：get_ah_premium\n"
        "计算：取当日全部 AH 股溢价率的中位数。\n"
        "经济含义：溢价率走高= A 股情绪过热/H 股被低估=均值回归力量增强。\n"
        "独立 alpha 特征：AH 溢价率是跨市场定价差异，与 A 股单边 beta 低相关。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_ah_premium(symbol=None)
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        ser = _read_series(df, "premium_rate")
        if ser.empty:
            return pd.Series(dtype=float)
        daily_median = ser.groupby(ser.index).median()
        if len(daily_median) < 20:
            return pd.Series(dtype=float)
        z = (daily_median - daily_median.rolling(252).mean()) / (
            daily_median.rolling(252).std() + 1e-12
        )
        return z.clip(-3, 3).dropna()


@FactorRegistry.register(
    "bond_stock_ratio",
    aliases=["债股比价", "bond_stock_relative"],
)
class BondStockRatioFactor(MacroFactorBase):
    """债券 vs 股票相对比价：10Y 国债收益率 / 沪深300 盈利收益率

    EPS(沪深300) / 10Y 国债收益率 = 股票相对债券的性价比。
    数值高=股票相对债券便宜=利好权益；数值低=债券性价比更高。
    这个比价的均值回归是跨资产的独立 alpha 来源。
    """

    name = "bond_stock_ratio"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "债券 vs 股票相对性价比"
    detail = (
        "数据来源：get_bond_yield, get_index_valuation\n"
        "计算：EPS(沪深300) / 10Y 国债收益率\n"
        "经济含义：FED 模型的 A 股版本。比值高=股票便宜，比值低=债券有吸引力。\n"
        "独立 alpha 特征：该比值反映大类资产相对定价，与股票方向性无关。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        try:
            yield_df = self.data_source.get_bond_yield()
            y10 = _read_series(yield_df, "yield_10y")
        except Exception:
            return pd.Series(dtype=float)

        try:
            idx_val = self.data_source.get_index_valuation(
                "000300.SH", end_date=end_date, count=500
            )
            pe = _read_series(idx_val, "pe")
        except Exception:
            return pd.Series(dtype=float)

        if y10.empty or pe.empty:
            return pd.Series(dtype=float)

        eps = 1.0 / (pe / 100.0)
        ratio = eps / (y10 / 100.0)
        ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()

        if len(ratio) < 120:
            return pd.Series(dtype=float)
        z = (ratio - ratio.rolling(252).mean()) / (ratio.rolling(252).std() + 1e-12)
        return z.clip(-3, 3).dropna()


@FactorRegistry.register(
    "cross_asset_reversal",
    aliases=["跨资产反转", "ca_reversal"],
)
class CrossAssetReversalFactor(MacroFactorBase):
    """跨资产短期反转：多资产动量信号的短期均值回归

    当多个资产的时序动量信号在短期内（5日）发生方向变化时，
    可能意味着短期超买/超卖，是跨资产的统计套利机会。
    """

    name = "cross_asset_reversal"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "跨资产短期反转信号（动量信号的5日变化）"
    detail = (
        "计算：cross_asset_momentum 的 5 日变化率的相反数。\n"
        "正值=跨资产动量短期回落=可能超卖反弹。\n"
        "独立 alpha 特征：纯统计套利信号，没有基本面方向性。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        try:
            f = FactorRegistry.get_or_none("cross_asset_momentum")
            if f is None:
                return pd.Series(dtype=float)
            mom = f.compute("", end_date=end_date)
        except Exception:
            return pd.Series(dtype=float)
        if mom.empty or len(mom) < 10:
            return pd.Series(dtype=float)
        reversal = -(mom - mom.shift(5))
        return reversal.dropna()
