"""
日内高频特征因子

包含已实现波动率（RealizedVolatility）与日内收益率偏度（IntradaySkewness）等基础高频特征因子。
基于 5 分钟分时数据计算。
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("realized_volatility", aliases=["realized_vol", "已实现波动率"])
class RealizedVolatilityFactor(FactorBase):
    """已实现波动率因子：基于日内 5 分钟收益率平方和计算。"""

    name = "realized_volatility"
    category = "intraday"
    description = "基于日内 5 分钟收益率计算的已实现波动率 (Realized Volatility)"
    detail = (
        "数据来源：基于 AKShare 接口获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列计算。\n"
        "构造/计算方法：\n"
        "1. 计算5分钟对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 已实现波动率：RV = √(Σrᵢ²)，其中 i=1,2,...,m，m为当日采样点数\n"
        "3. 年化波动率 = RV × √252（252为年交易日数量）\n"
        "注：代码中使用 sqrt(252 * 48) 进行年化，48 = 4小时 × 12根K线/小时（A股每日48根5分钟K线）。\n"
        "经济含义：衡量股票在日内的价格波动剧烈程度，"
        "是经典已实现波动率（Realized Volatility）的高频实现。\n"
        "符号处理/解读：始终为非负值。值越大表示日内波动越剧烈，风险越高。\n"
        "缺失处理：当日分时数据为空、缺少 close 列或收益率不足 2 个时返回 NaN。\n"
        "使用场景/局限：适用于高频波动率建模、风险管理与资产定价。"
        "年化假设 252 个交易日 × 48 个 5 分钟时段，"
        "实际交易时段数可能因市场不同而存在差异。"
    )

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        # 获取分时数据 (由于 AKShare 每次获取一天的分时，我们根据 end_date 获取)
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        
        # 为了获取序列，可能需要循环获取多天，但这里简化为只算一天的快照
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        # 计算日内收益率
        df = df.sort_index()
        intraday_returns = df["close"].pct_change(fill_method=None).dropna()
        
        # 修复：当数据不足时返回 NaN 而不是 0
        if len(intraday_returns) < 2:
            return pd.Series([np.nan], index=[pd.Timestamp(date_str)])
        
        # RV = sqrt(sum(r^2)), annualized for ~48 bars per day
        rv = np.sqrt(np.sum(intraday_returns**2)) * np.sqrt(252 * 48)
        
        return pd.Series([rv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_skewness", aliases=["intraday_skew", "日内偏度"])
class IntradaySkewnessFactor(FactorBase):
    """日内收益率偏度因子：衡量日内价格变动的不对称性。"""

    name = "intraday_skewness"
    category = "intraday"
    description = "基于日内 5 分钟收益率计算的偏度 (Skewness)"
    detail = (
        "数据来源：基于 AKShare 接口获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列计算。\n"
        "构造/计算方法：\n"
        "1. 计算5分钟收益率：rᵢ = (Closeᵢ - Closeᵢ₋₁) / Closeᵢ₋₁\n"
        "2. 偏度公式：Skew = [n/(n-1)/(n-2)] × Σ[(rᵢ - r̄)/σ]³\n"
        "其中 n 为收益率数量，r̄ 为均值，σ 为标准差\n"
        "注：使用 pandas 内置 skew() 方法计算，衡量收益率分布的不对称性。\n"
        "经济含义：衡量日内收益率分布的不对称性。正偏表示正收益率尾部更长，"
        "负偏表示负收益率尾部更长。\n"
        "符号处理/解读：正值表示收益分布右偏（极端正收益频率较高），"
        "负值表示左偏（极端负收益频率较高），零值表示对称。\n"
        "缺失处理：当日分时数据为空、缺少 close 列或收益率不足 10 个时返回空 Series。\n"
        "使用场景/局限：用于识别日内价格运动的非对称性，"
        "可结合其他因子判断市场情绪与买卖压力。偏度对极端值较为敏感。"
    )

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        intraday_returns = df["close"].pct_change(fill_method=None).dropna()
        if len(intraday_returns) < 10:
            return pd.Series(dtype=float)
            
        skew = intraday_returns.skew()
        
        return pd.Series([skew], index=[pd.Timestamp(date_str)])
