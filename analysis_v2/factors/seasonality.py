"""收益季节性与隔夜收益因子

覆盖 docs/factors/economic_completeness_audit.md 的季节性(P1)与隔夜收益(P1)缺口。
均为日频价格即可构建，无需新数据。

因子:
    - return_seasonality: 同月历史收益季节性（Heston-Sadka 2008）
    - overnight_return_20: 隔夜收益（open/pre_close-1）的20日均值
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register(
    "return_seasonality", aliases=["RETURN_SEASONALITY", "收益季节性", "同月效应"]
)
class ReturnSeasonalityFactor(FactorBase):
    """同月历史收益季节性（Heston-Sadka 2008）。"""

    name = "return_seasonality"
    category = "seasonality"
    description = (
        "同月历史收益季节性（Heston-Sadka 2008）— 过去N年同一日历月的平均月收益"
    )
    min_history = 1300
    detail = (
        "数据来源：get_stock_daily(close)\n"
        "构造/计算方法（Heston & Sadka 2008）：\n"
        "1. 由日线聚合月收益（每月最后收盘/上月最后收盘-1）\n"
        "2. 对每个交易日，取其所处日历月在过去最多5年（不含当月）的同月月收益均值\n"
        "3. 结果前向填充到日频\n"
        "经济含义：个股收益存在稳定的日历月季节性（某些月份系统性偏强/偏弱），"
        "历史同月表现对未来同月收益有预测力\n"
        "缺失处理：历史同月样本为空时返回NaN；需较长历史（约5年）才稳定；截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要约5年历史来累积同月样本
        fetch = max(count + WARMUP_MARGIN, 1300) if count else 1300
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        idx = pd.to_datetime(close.index)
        close.index = idx
        # 月末收盘 → 月收益
        monthly_close = close.resample("ME").last()
        monthly_ret = monthly_close.pct_change(fill_method=None)
        month_of = monthly_ret.index.month

        # 对每个月末，取过去最多5年（60个月）内同一日历月的历史均值（不含当月）
        seasonal = pd.Series(index=monthly_ret.index, dtype=float)
        vals = monthly_ret.to_numpy(dtype=float)
        for i in range(len(monthly_ret)):
            lo = max(0, i - 60)
            hist_mask = (month_of[lo:i] == month_of[i])
            hist_vals = vals[lo:i][hist_mask]
            hist_vals = hist_vals[np.isfinite(hist_vals)]
            seasonal.iloc[i] = np.mean(hist_vals) if len(hist_vals) > 0 else np.nan

        # 前向填充回日频
        result = seasonal.reindex(idx, method="ffill")
        return _trim_result(result, count)


@FactorRegistry.register(
    "overnight_return_20", aliases=["OVERNIGHT_RETURN_20", "隔夜收益"]
)
class OvernightReturn20Factor(FactorBase):
    """隔夜收益（open/pre_close-1）的20日均值。"""

    name = "overnight_return_20"
    category = "sentiment"
    description = "隔夜收益20日均值 = mean(开盘价/前收盘-1)，隔夜/日内收益分解异象"
    min_history = 20
    detail = (
        "数据来源：get_stock_daily(open, pre_close/close)\n"
        "构造/计算方法：\n"
        "隔夜收益 overnight_t = 开盘价_t / 前收盘价_{t-1} - 1，取20日均值\n"
        "（有 pre_close 列时直接用，否则用 close.shift(1) 代替前收盘）\n"
        "经济含义：隔夜与日内收益由不同投资者结构驱动（隔夜含散户情绪/隔夜消息，"
        "日内含机构交易）。隔夜收益的持续性被文献记录为一类收益分解异象\n"
        "缺失处理：open或前收盘缺失时返回NaN；纯日频构造，不需分钟数据；截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch, adjust="qfq"
        )
        if df.empty or "open" not in df.columns:
            return pd.Series(dtype=float)

        open_px = df["open"].astype(float)
        if "pre_close" in df.columns:
            prev_close = df["pre_close"].astype(float)
        else:
            prev_close = df["close"].astype(float).shift(1)
        overnight = safe_divide(open_px, prev_close) - 1
        result = overnight.rolling(window=20).mean()
        return _trim_result(result, count)
