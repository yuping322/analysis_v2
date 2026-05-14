"""
量价资金流因子模块

包含以下因子：
    - cmf_20: Chaikin Money Flow（20日资金流向）
    - force_index / force_index_ma: 强力指数及其13日EMA均线
    - vwma_20: 20日成交量加权移动平均
    - price_vwma_ratio: 价格相对VWMA偏离度
    - obv_slope: OBV近5日斜率（变化量）

CMF、Force Index、VWMA、OBV斜率等量价结合因子

用法：
    from analysis_v2.factors import compute_factor
    cmf = compute_factor("cmf_20", "000001.XSHE")
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register("cmf_20", aliases=["CMF_20", "cmf"])
class CMF20Factor(FactorBase):
    name = "cmf_20"
    category = "money_flow"
    description = "Chaikin Money Flow（20日资金流向）"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. MFV = ((Close - Low) - (High - Close)) / (High - Low) × Volume\n2. CMF = Σ(MFV, 20) / Σ(Volume, 20)\n注：-1到1之间，>0为资金流入，<0为资金流出\n"
        "经济含义：衡量20日内资金流入/流出的累积强度\n"
        "符号处理/解读：正值=资金净流入，负值=资金净流出；CMF>0.15 强流入，CMF<-0.15 强流出\n"
        "缺失处理：行情缺失返回空 Series；H-L=0 或 V之和=0 时返回 NaN\n"
        "使用场景/局限：常用于识别资金背离(价格新高但CMF走弱)；20日窗口适合中期趋势判断"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl = df["high"] - df["low"]
        hl = hl.replace(0, np.nan)
        mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / hl
        mfv = mfm * df["volume"]

        vol_sum = df["volume"].rolling(window=20).sum()
        vol_sum_safe = vol_sum.replace(0, np.nan)
        cmf = mfv.rolling(window=20).sum() / vol_sum_safe
        return _trim_result(cmf, count)


@FactorRegistry.register("force_index", aliases=["FORCE_INDEX"])
class ForceIndexFactor(FactorBase):
    name = "force_index"
    category = "money_flow"
    description = "强力指数（价格变化方向与成交量的结合）"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. Force(1) = (Closeₜ - Closeₜ₋₁) × Volumeₜ × 1000（放大千倍）\n2. Force(13) = EMA(Force(1), span=13)\n"
        "经济含义：将价格变化方向与成交量结合，衡量每单位价格变化背后的资金力量\n"
        "符号处理/解读：正值=上涨放量(多头力量强)，负值=下跌放量(空头力量强)；绝对值越大信号越强\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：原始值波动较大，通常需结合均线使用；是 ForceIndexMAFactor 的基础输入"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        result = (df["close"] - df["close"].shift(1)) * df["volume"]
        return _trim_result(result, count)


@FactorRegistry.register("force_index_ma", aliases=["FORCE_INDEX_MA"])
class ForceIndexMAFactor(FactorBase):
    name = "force_index_ma"
    category = "money_flow"
    description = "强力指数均线（13日EMA平滑）"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. Force(1) = (Closeₜ - Closeₜ₋₁) × Volumeₜ × 1000（放大千倍）\n2. Force(13) = EMA(Force(1), span=13)\n"
        "经济含义：消除强力指数的短期噪音，反映中期资金推动力\n"
        "符号处理/解读：正值=中期多头趋势，负值=中期空头趋势；零轴转折为交易信号\n"
        "缺失处理：行情或成交量缺失返回空 Series；EMA初期返回 NaN\n"
        "使用场景/局限：13日EMA适用于中线操作；趋势市表现优于震荡市"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        fi = (df["close"] - df["close"].shift(1)) * df["volume"]
        result = fi.ewm(span=13, adjust=False).mean()
        return _trim_result(result, count)


@FactorRegistry.register("vwma_20", aliases=["VWMA_20"])
class VWMA20Factor(FactorBase):
    name = "vwma_20"
    category = "money_flow"
    description = "20日成交量加权移动平均"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. VWMA(N) = Σ(Closeᵢ × Volumeᵢ) / Σ(Volumeᵢ)，i 从 t-N+1 到 t\n"
        "经济含义：相比简单移动平均(SMA)，更重视高成交量日的价格水平\n"
        "符号处理/解读：价格在VWMA之上=多头支撑，在VWMA之下=空头压制\n"
        "缺失处理：行情或成交量缺失返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：常用于判断趋势支撑/阻力；放量日对VWMA影响更大，适合趋势跟踪策略"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import vwma

        result = vwma(df["close"], df["volume"], 20)
        return _trim_result(result, count)


@FactorRegistry.register("price_vwma_ratio", aliases=["PRICE_VWMA_RATIO"])
class PriceVWMARatioFactor(FactorBase):
    name = "price_vwma_ratio"
    category = "money_flow"
    description = "价格相对VWMA的偏离度"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：close / VWMA(close, volume, 20) - 1\n"
        "经济含义：当前收盘价相对于20日成交量加权均价的偏离程度\n"
        "符号处理/解读：正值=价格在VWMA之上，负值=在VWMA之下；绝对值越大偏离越严重\n"
        "缺失处理：行情或成交量缺失返回空 Series；VWMA为零时返回 NaN\n"
        "使用场景/局限：可用于均值回归策略(偏离度极大时回归)；极端偏离可能预示趋势转折"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import vwma

        vwma_val = vwma(df["close"], df["volume"], 20)
        result = safe_divide(df["close"], vwma_val) - 1
        return _trim_result(result, count)


@FactorRegistry.register("obv_slope", aliases=["OBV_SLOPE"])
class OBVSlopeFactor(FactorBase):
    name = "obv_slope"
    category = "money_flow"
    description = "OBV近5日斜率（变化量）"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. 如果 Closeₜ > Closeₜ₋₁：OBVₜ = OBVₜ₋₁ + Volumeₜ\n2. 如果 Closeₜ < Closeₜ₋₁：OBVₜ = OBVₜ₋₁ - Volumeₜ\n3. 如果 Closeₜ = Closeₜ₋₁：OBVₜ = OBVₜ₋₁\n4. slope = OBVₜ - OBVₜ₋₅\n"
        "经济含义：OBV的短期变化量，反映近5日量能累积速度\n"
        "符号处理/解读：正值=近5日OBV上升(量能正累积)，负值=OBV下降(量能负累积)\n"
        "缺失处理：行情或成交量缺失返回空 Series；不足5日数据返回 NaN\n"
        "使用场景/局限：OBV斜率与价格背离为经典信号(价涨OBV跌=资金出逃)；值为变化量而非严格斜率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import obv

        obv_val = obv(df["close"], df["volume"])
        result = obv_val - obv_val.shift(5)
        return _trim_result(result, count)
