"""
横盘强度因子

衡量价格在固定窗口内的紧凑程度。值越接近1，横盘越紧，突破势能越大。
"""

from __future__ import annotations

import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register("consolidation_60", aliases=["CONS_60", "consolidation"])
class Consolidation60Factor(FactorBase):
    name = "consolidation_60"
    category = "volatility"
    description = "60日横盘强度: 1 - (60日最高-最低)/60日收盘中位数"
    detail = (
        "数据来源：日线行情 (stock_daily: high, low, close)\n"
        "构造/计算方法：\n"
        "1. 计算60日最高价：high_max = rolling_max(high, 60)\n"
        "2. 计算60日最低价：low_min = rolling_min(low, 60)\n"
        "3. 计算60日收盘中位数：close_med = rolling_median(close, 60)\n"
        "4. 横盘强度 = 1 - (high_max - low_min) / (close_med + 1e-12)\n"
        "注：分母加1e-12防止除零\n"
        "经济含义：衡量价格在60日窗口内的横向整理程度；值越接近1表示横盘越紧凑，\n"
        "突破后的潜在爆发力越大；值越接近0表示价格仍在宽幅震荡\n"
        "符号处理/解读：取值(0, 1)，>0.80视为高度横盘（窄幅震荡），<0.50视为宽幅波动\n"
        "缺失处理：至少需要前60笔数据才能计算首个有效值，不足时返回NaN\n"
        "使用场景/局限：用于横盘突破类策略的输入端，识别蓄力充分的标的；\n"
        "在单边趋势中可能持续给出低值（因为价差始终较大），属于正常行为"
    )
    min_data_count = 60

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].rolling(60).max()
        low = df["low"].rolling(60).min()
        median = df["close"].rolling(60).median()
        result = 1.0 - (high - low) / (median + 1e-12)
        return _trim_result(result, count)
