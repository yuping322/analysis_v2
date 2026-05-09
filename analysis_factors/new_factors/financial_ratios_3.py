"""
财报比率因子 (第三组) — 需要长期历史数据的因子

DEGM_8y, roe_ttm_8y, roa_ttm_8y, margin_stability

数据源: finance_indicators (roe, roa, gross_profit_margin)
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import numpy as np

from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.core.utils import safe_divide


def _col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


def _geomean_8y(series: pd.Series) -> pd.Series:
    """8年几何平均增长率: (Π(1+r_i))^(1/8) - 1"""
    if series is None or len(series.dropna()) < 8:
        return pd.Series(dtype=float)
    values = series.dropna().sort_index().tail(8)
    geomean = (1 + values).prod() ** (1 / len(values)) - 1
    return pd.Series([geomean], index=[values.index[-1]])


def _rolling_std(series: pd.Series, periods: int = 8) -> pd.Series:
    """滚动标准差"""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return series.rolling(window=periods, min_periods=2).std()


# ============================================================================
#  1. DEGM_8y = (1 + DEGM)^(1/8) - 1
#     DEGM = (gross_margin_t - gross_margin_{t-4}) / |gross_margin_{t-4}|
# ============================================================================
@FactorRegistry.register("DEGM", aliases=["degm", "毛利率增长率"])
class DEGMFactor(FactorBase):
    name = "DEGM"
    category = "quality"
    description = "毛利率增长率: (gm_t - gm_{t-4}) / |gm_{t-4}|"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        gm = _col(ind, ["gross_profit_margin"])
        if gm is None or len(gm.dropna()) < 5:
            return pd.Series(dtype=float)

        gm = gm.sort_index()
        result = safe_divide(gm - gm.shift(4), gm.shift(4).abs())

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


@FactorRegistry.register("DEGM_8y", aliases=["degm_8y", "8年复合毛利率增长"])
class DEGM8YFactor(FactorBase):
    name = "DEGM_8y"
    category = "quality"
    description = "(1 + DEGM)^(1/8) - 1: 8年复合毛利率增长率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        gm = _col(ind, ["gross_profit_margin"])
        if gm is None or len(gm.dropna()) < 5:
            return pd.Series(dtype=float)

        gm = gm.sort_index()
        degm = safe_divide(gm - gm.shift(4), gm.shift(4).abs())

        degm = degm.dropna()
        if len(degm) == 0:
            return pd.Series(dtype=float)

        rolling_result = pd.Series(dtype=float)
        for i in range(7, len(degm)):
            window = degm.iloc[i - 7:i + 1]
            if len(window) >= 4:
                val = (1 + window).prod() ** (1 / 8) - 1
                rolling_result = pd.concat(
                    [rolling_result, pd.Series([val], index=[degm.index[i]])]
                )

        if end_date:
            rolling_result = rolling_result[rolling_result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            rolling_result = rolling_result.tail(count)
        return rolling_result


# ============================================================================
#  2. roe_ttm_8y — 8年几何平均ROE
# ============================================================================
@FactorRegistry.register("roe_ttm_8y", aliases=["roe_ttm_8y", "8年滚动ROE"])
class RoeTTM8YFactor(FactorBase):
    name = "roe_ttm_8y"
    category = "financial"
    description = "ROE TTM 8年几何平均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        roe = _col(ind, ["roe"])
        if roe is None or len(roe.dropna()) < 8:
            return pd.Series(dtype=float)

        roe = roe.sort_index() / 100.0

        result = pd.Series(dtype=float)
        for i in range(7, len(roe)):
            window = roe.iloc[i - 7:i + 1]
            if window.notna().all() and (1 + window).gt(0).all():
                val = (1 + window).prod() ** (1 / 8) - 1
                result = pd.concat(
                    [result, pd.Series([val], index=[roe.index[i]])]
                )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  3. roa_ttm_8y — 8年几何平均ROA
# ============================================================================
@FactorRegistry.register("roa_ttm_8y", aliases=["roa_ttm_8y", "8年滚动ROA"])
class RoaTTM8YFactor(FactorBase):
    name = "roa_ttm_8y"
    category = "financial"
    description = "ROA TTM 8年几何平均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        roa = _col(ind, ["roa"])
        if roa is None or len(roa.dropna()) < 8:
            return pd.Series(dtype=float)

        roa = roa.sort_index() / 100.0

        result = pd.Series(dtype=float)
        for i in range(7, len(roa)):
            window = roa.iloc[i - 7:i + 1]
            if window.notna().all() and (1 + window).gt(0).all():
                val = (1 + window).prod() ** (1 / 8) - 1
                result = pd.concat(
                    [result, pd.Series([val], index=[roa.index[i]])]
                )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  4. margin_stability — 毛利率近N期标准差 (默认8期)
# ============================================================================
@FactorRegistry.register("margin_stability", aliases=["margin_stability", "毛利率标准差"])
class MarginStabilityFactor(FactorBase):
    name = "margin_stability"
    category = "financial"
    description = "毛利率近N期标准差 (默认8期)，衡量盈利稳定性"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        gm = _col(ind, ["gross_profit_margin"])
        if gm is None or len(gm.dropna()) < 2:
            return pd.Series(dtype=float)

        periods = kwargs.get("periods", 8)
        gm = gm.sort_index()
        result = gm.rolling(window=periods, min_periods=2).std()

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result
