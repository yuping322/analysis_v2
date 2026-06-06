"""
风险/动量补充因子 — beta_raw, relative_strength, maximum_margin
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core.utils import safe_divide
from analysis_v2.factors.base import FactorBase, FactorRegistry


def _get_market_returns(data_source, market_index_symbol, end_date, count=500):
    """获取市场基准收益率序列

    优先使用市场指数，fallback 到 None。
    """
    try:
        idx = data_source.get_index_daily(
            market_index_symbol, end_date=end_date, count=count
        )
        if idx is not None and not idx.empty:
            close_col = "close" if "close" in idx.columns else idx.columns[0]
            ret = idx[close_col].pct_change()
            if "date" in idx.columns:
                ret.index = pd.to_datetime(idx["date"])
            return ret
    except Exception:
        pass
    return None


@FactorRegistry.register("beta_raw_extra", aliases=["BETA_RAW_EXTRA"])
class RawBetaExtraFactor(FactorBase):
    """原始贝塔 — 简单OLS回归, 不做EWM衰减, window=252"""

    name = "beta_raw_extra"
    category = "risk_factors"
    description = "原始贝塔: 252日简单OLS回归β (不EWM衰减, 对标商业源beta_raw)"
    market_index_symbol = "000300.SH"
    detail = {
        "数据来源": "个股日收益率: get_stock_daily(close); 市场指数日收益率: get_index_daily(000300.SH close)",
        "构造/计算方法": "β = cov(stock_return, market_return) / var(market_return)，使用252日滚动窗口计算",
        "经济含义": "衡量个股相对于市场的系统性风险暴露，反映市场上涨下跌时个股的敏感程度",
        "符号处理/解读": "β>1表示高风险高波动(攻击型); β<1表示低波动(防御型); β=1与市场同步",
        "缺失处理": "若个股数据少于252日或市场指数获取失败，返回空Series；min_periods=20允许早期有较大不确定性",
        "使用场景/局限": "适用于风险管理和大盘择时；β存在均值回归特性；不反映特质风险；中国A股β有效性有限",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=500)
        if df is None or df.empty or len(df) < 252:
            return pd.Series(dtype=float)

        stock_ret = df["close"].pct_change()
        if "date" in df.columns:
            stock_ret.index = pd.to_datetime(df["date"])
        market_ret = _get_market_returns(
            self.data_source, self.market_index_symbol, end_date, count=500
        )
        if market_ret is None:
            return pd.Series(dtype=float)

        # OLS beta = cov(stock, market) / var(market)
        rolling_cov = stock_ret.rolling(252, min_periods=20).cov(market_ret)
        rolling_var = market_ret.rolling(252, min_periods=20).var().replace(0, np.nan)
        beta = rolling_cov / rolling_var

        return beta


@FactorRegistry.register("relative_strength", aliases=["RELATIVE_STRENGTH"])
class RelativeStrengthFactor(FactorBase):
    """相对强度 — 个股累计收益 / 市场累计收益"""

    name = "relative_strength"
    category = "momentum"
    description = "相对强度: 个股累计收益 / 市场累计收益 (20日)"
    market_index_symbol = "000300.SH"
    detail = {
        "数据来源": "个股日收益率: get_stock_daily(close); 市场指数日收益率: get_index_daily(000300.SH close)",
        "构造/计算方法": "相对强度 = 个股累计收益 / 市场累计收益 = cumprod(1+stock_ret) / cumprod(1+market_ret)",
        "经济含义": "衡量个股相对市场的超额收益能力，反映个股的相对强弱程度",
        "符号处理/解读": "值>1表示个股强于市场；值<1表示弱于市场；持续>1是强势股特征",
        "缺失处理": "若市场指数获取失败，默认用0收益(个股累计收益直接作为结果)",
        "使用场景/局限": "适用于动量策略和强势股筛选；相对强度具有均值回归特性；短期指标，20日窗口较敏感",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=300)
        if df is None or df.empty:
            return pd.Series(dtype=float)

        ret = df["close"].pct_change().fillna(0)
        if "date" in df.columns:
            ret.index = pd.to_datetime(df["date"])
        cum_ret = (1 + ret).cumprod()
        market_ret = _get_market_returns(
            self.data_source, self.market_index_symbol, end_date, count=300
        )
        if market_ret is None:
            market_ret = pd.Series(0, index=ret.index)
        cum_market = (1 + market_ret.fillna(0)).cumprod()

        strength = safe_divide(cum_ret, cum_market, fill_value=0.0)
        return strength


@FactorRegistry.register("maximum_margin", aliases=["MAXIMUM_MARGIN"])
class MaximumMarginFactor(FactorBase):
    """最大涨幅 — 20日内最大单日涨幅"""

    name = "maximum_margin"
    category = "risk_factors"
    description = "最大涨幅: 20日滚动最大单日收益率"
    detail = {
        "数据来源": "个股日收益率: get_stock_daily(close).pct_change()",
        "构造/计算方法": "20日滚动窗口内最大单日收益率 = rolling(20).max()",
        "经济含义": "衡量短期内个股的最大潜在涨幅，反映股票的波动性和价格冲击程度",
        "符号处理/解读": "值越高表示该股在某时段内有剧烈上涨；反映股票的日内最大波动；可识别异动股票",
        "缺失处理": "若日收益率数据不足，返回空Series；min_periods=5允许早期计算",
        "使用场景/局限": "适用于风险管理和异常检测；可识别庄股和事件驱动机会；单独使用意义有限，需结合其他因子",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=300)
        if df is None or df.empty:
            return pd.Series(dtype=float)

        ret = df["close"].pct_change()
        max_margin = ret.rolling(20, min_periods=5).max()
        return max_margin


# Backward-compatible alias
RawBetaFactor = RawBetaExtraFactor
