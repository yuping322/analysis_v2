"""
分析师预测因子

predicted_earnings_to_price_ratio, short_term_predicted_earnings_growth,
long_term_predicted_earnings_growth

数据源:
  - analyst_forecast (eps_mean) — 分析师一致预期EPS
  - stock_daily (close) — 收盘价
  - finance_indicators (eps) — 历史EPS

注意: 当前 analyst_forecast 仅包含 eps_mean 和 num_analysts，
不包含多年期预测数据。long_term_predicted_* 暂时返回空。
"""
from __future__ import annotations
from typing import Optional
import logging

import pandas as pd
import numpy as np

from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.core.utils import safe_divide

logger = logging.getLogger(__name__)


def _col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


# ============================================================================
#  1. predicted_earnings_to_price_ratio = eps_mean / close
# ============================================================================
@FactorRegistry.register(
    "predicted_earnings_to_price_ratio",
    aliases=["predicted_earnings_to_price_ratio", "预测EPS/C"],
)
class PredictedEarningsToPriceFactor(FactorBase):
    name = "predicted_earnings_to_price_ratio"
    category = "valuation"
    description = "分析师预测EPS / 收盘价"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        forecast = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if forecast is None or forecast.empty:
            return pd.Series(dtype=float)

        eps_fc = _col(forecast, ["eps_mean", "eps"])
        if eps_fc is None or eps_fc.dropna().empty:
            return pd.Series(dtype=float)

        daily = self.data_source.get_stock_daily(
            [symbol], end_date=end_date, adjust="none",
        )
        if daily is None or daily.empty or "close" not in daily.columns:
            return pd.Series(dtype=float)

        daily = daily.set_index("date") if "date" in daily.columns else daily
        close = daily["close"].astype(float)

        result = pd.Series(dtype=float)
        for dt in eps_fc.index:
            dt_ts = pd.Timestamp(dt)
            available = close[close.index <= dt_ts]
            if available.empty:
                continue
            latest_close = available.iloc[-1]
            val = safe_divide(pd.Series([eps_fc.loc[dt]]), pd.Series([latest_close])).iloc[0]
            result = pd.concat(
                [result, pd.Series([val], index=[dt_ts])]
            )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  2. short_term_predicted_earnings_growth = (eps_fc - eps_hist) / |eps_hist|
# ============================================================================
@FactorRegistry.register(
    "short_term_predicted_earnings_growth",
    aliases=["short_term_predicted_earnings_growth", "短期预测盈利增长"],
)
class ShortTermPredictedEarningsGrowthFactor(FactorBase):
    name = "short_term_predicted_earnings_growth"
    category = "growth"
    description = "(当年预测EPS - 上年EPS) / |上年EPS|"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        forecast = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if forecast is None or forecast.empty:
            return pd.Series(dtype=float)

        eps_fc = _col(forecast, ["eps_mean", "eps"])
        if eps_fc is None or eps_fc.dropna().empty:
            return pd.Series(dtype=float)

        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        eps_hist = _col(ind, ["eps"])
        if eps_hist is None or eps_hist.dropna().empty:
            return pd.Series(dtype=float)

        eps_fc = eps_fc.sort_index()
        eps_hist = eps_hist.sort_index()

        result = pd.Series(dtype=float)
        for dt in eps_fc.index:
            dt_ts = pd.Timestamp(dt)
            prior = eps_hist[eps_hist.index < dt_ts]
            if prior.empty:
                continue
            prior_eps = prior.iloc[-1]
            if prior_eps == 0:
                continue
            val = (eps_fc.loc[dt] - prior_eps) / abs(prior_eps)
            result = pd.concat(
                [result, pd.Series([val], index=[dt_ts])]
            )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  3. long_term_predicted_earnings_growth — 需多年期预测，暂无数据
# ============================================================================
@FactorRegistry.register(
    "long_term_predicted_earnings_growth",
    aliases=["long_term_predicted_earnings_growth", "长期预测盈利增长"],
)
class LongTermPredictedEarningsGrowthFactor(FactorBase):
    name = "long_term_predicted_earnings_growth"
    category = "growth"
    description = "(下年预测EPS - 当年预测EPS) / |当年预测EPS| — 需多年期分析预测，暂无数据"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        logger.warning(
            "long_term_predicted_earnings_growth not available for %s: "
            "requires multi-year analyst EPS forecast (year+1, year+2). "
            "Consider Tushare Pro forecast API.",
            symbol,
        )
        return pd.Series(dtype=float)
