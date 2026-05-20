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

BLOCKED_BY_DATA: 需要 analyst_forecast + valuation + finance_indicators 数据立方体。
"""

from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.core.utils import safe_divide
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.commercial._commercial_utils import _col
from analysis_v2.factors.compute_fallback_factor import (
    PHASE1_ANCHOR_CLOSE,
    ComputeFallbackFactor,
)

logger = logging.getLogger(__name__)


# ============================================================================
#  1. predicted_earnings_to_price_ratio = eps_mean / close
#  BLOCKED_BY_DATA: 需要 analyst_forecast cube (eps_mean)
# ============================================================================
@FactorRegistry.register(
    "predicted_earnings_to_price_ratio",
    aliases=["predicted_earnings_to_price_ratio", "预测EPS/C"],
)
class PredictedEarningsToPriceFactor(ComputeFallbackFactor):
    """分析师预测EPS / 收盘价因子。

    BLOCKED_BY_DATA: 需要 analyst_forecast cube (eps_mean)。
    """

    name = "predicted_earnings_to_price_ratio"
    category = "valuation"
    description = "分析师预测EPS / 收盘价"
    detail = {
        "数据来源": "分析师一致预期: get_analyst_forecast(eps_mean); 个股日行情: get_stock_daily(close)",
        "构造/计算方法": "预测EPS / 收盘价 = eps_mean / close，用于计算预测市盈率(P/E)的倒数",
        "经济含义": "衡量基于分析师预测的估值水平，是预测PEG和成长股估值的基础指标",
        "符号处理/解读": "值越高表示相对估值越便宜；类比PE的倒数(E/P)；需结合行业平均比较",
        "缺失处理": "若分析师预测或收盘价数据缺失或为空，返回空Series",
        "使用场景/局限": "适用于估值分析和价值筛选；依赖分析师预测准确性；预测可能过于乐观；中国A股分析师覆盖有限",
    }
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        forecast = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if forecast is None or forecast.empty:
            return pd.Series(dtype=float)

        eps_fc = _col(forecast, ["eps_mean", "eps"])
        if eps_fc is None or eps_fc.dropna().empty:
            return pd.Series(dtype=float)

        daily = self.data_source.get_stock_daily(
            [symbol],
            end_date=end_date,
            adjust="none",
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
            val = safe_divide(
                pd.Series([eps_fc.loc[dt]]), pd.Series([latest_close])
            ).iloc[0]
            result = pd.concat([result, pd.Series([val], index=[dt_ts])])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  2. short_term_predicted_earnings_growth = (eps_fc - eps_hist) / |eps_hist|
#  BLOCKED_BY_DATA: 需要 analyst_forecast + finance_indicators cubes
# ============================================================================
@FactorRegistry.register(
    "short_term_predicted_earnings_growth",
    aliases=["short_term_predicted_earnings_growth", "短期预测盈利增长"],
)
class ShortTermPredictedEarningsGrowthFactor(ComputeFallbackFactor):
    """短期预测盈利增长因子。

    BLOCKED_BY_DATA: 需要 analyst_forecast cube (eps_mean) + finance_indicators cube (eps)。
    """

    name = "short_term_predicted_earnings_growth"
    category = "growth"
    description = "(当年预测EPS - 上年EPS) / |上年EPS|"
    detail = {
        "数据来源": "分析师一致预期: get_analyst_forecast(eps_mean); 历史财务指标: get_finance_indicators(eps)",
        "构造/计算方法": "(当年预测EPS - 上年历史EPS) / |上年EPS|，衡量盈利增长变化率",
        "经济含义": "衡量分析师预测的短期盈利增长能力，反映市场对企业业绩改善的预期",
        "符号处理/解读": "正值表示预期盈利增长；负值表示预期盈利下滑；绝对值越大变化幅度越大",
        "缺失处理": "若预测EPS或历史EPS缺失或为空，返回空Series；上年EPS为0时跳过计算",
        "使用场景/局限": "适用于成长股筛选和盈利预测；依赖分析师预测准确性；注意基数效应；高增长未必代表估值合理",
    }
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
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
            result = pd.concat([result, pd.Series([val], index=[dt_ts])])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  3. long_term_predicted_earnings_growth — 需多年期预测，暂无数据
#  BLOCKED_BY_DATA: 需要多年期 analyst_forecast cube (eps_mean_year+1, eps_mean_year+2)
# ============================================================================
@FactorRegistry.register(
    "long_term_predicted_earnings_growth",
    aliases=["long_term_predicted_earnings_growth", "长期预测盈利增长"],
)
class LongTermPredictedEarningsGrowthFactor(ComputeFallbackFactor):
    """长期预测盈利增长因子。

    BLOCKED_BY_DATA: 需要多年期分析师预测数据: get_analyst_forecast(eps_mean_year+1, eps_mean_year+2)。
    当前数据源暂不支持。
    """

    name = "long_term_predicted_earnings_growth"
    category = "growth"
    description = (
        "(下年预测EPS - 当年预测EPS) / |当年预测EPS| — 需多年期分析预测，暂无数据"
    )
    detail = {
        "数据来源": "需要多年期分析师预测数据: get_analyst_forecast(eps_mean_year+1, eps_mean_year+2) — 当前数据源暂不支持",
        "构造/计算方法": "(下年预测EPS - 当年预测EPS) / |当年预测EPS|，设计公式如上述，当前返回空Series",
        "经济含义": "衡量分析师预测的长期(跨年度)盈利增长能力，反映企业持续成长性预期",
        "符号处理/解读": "正值表示预期长期增长；负值表示预期长期衰退；该指标是PEG估值的重要组成",
        "缺失处理": "当前数据源不支持多年期预测，返回空Series并记录warning日志；未来可接入Tushare Pro多年期预测",
        "使用场景/局限": "适用于长期成长性评估；多年期预测准确率更低；中国A股分析师覆盖深度有限；建议结合短期预测综合判断",
    }
    inputs = PHASE1_ANCHOR_CLOSE

    _warned = False

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if not self._warned:
            logger.warning(
                "long_term_predicted_earnings_growth not available: "
                "requires multi-year analyst EPS forecast (year+1, year+2). "
                "Consider Tushare Pro forecast API.",
            )
            type(self)._warned = True
        return pd.Series(dtype=float)
