"""
技术因子

基于 core.indicators 实现的技术因子
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from ..core.config import WARMUP_MARGIN
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from ..indicators import atr, boll, boll_width, ema, kdj, ma, macd, momentum, roc, rsi
from ._vectorize import get_or_create_ctx, vec_to_wide
from .base import FactorBase, FactorRegistry


def _plrc_slope(close_series, window):
    """Normalized linear regression slope: (close / mean(close)) = beta * t + alpha"""

    def _slope(x):
        if len(x) < 2:
            return np.nan
        y = x / np.mean(x)
        t = np.arange(len(y))
        coeffs = np.polyfit(t, y, 1)
        return coeffs[0]

    return close_series.rolling(window=window).apply(_slope, raw=True)


@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 取最近 n=5 个交易日的收盘价序列 [C₁, C₂, C₃, C₄, C₅]\n"
        "2. 求和：S = C₁ + C₂ + C₃ + C₄ + C₅\n"
        "3. 均值：MA(5) = S / 5\n"
        "公式：MA(n) = Σ(Closeᵢ) / n，i 从 t-n+1 到 t\n"
        "注：本实现调用 indicators.ma(df['close'], 5)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 5)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ma(5), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ma_10", aliases=["MA10", "ma10"])
class MA10Factor(FactorBase):
    name = "ma_10"
    category = "technical"
    description = "10日移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 取最近 n=10 个交易日的收盘价序列 [C₁, C₂, ..., C₁₀]\n"
        "2. 求和：S = C₁ + C₂ + ... + C₁₀\n"
        "3. 均值：MA(10) = S / 10\n"
        "公式：MA(n) = Σ(Closeᵢ) / n，i 从 t-n+1 到 t\n"
        "注：本实现调用 indicators.ma(df['close'], 10)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 10)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ma(10), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ma_20", aliases=["MA20", "ma20"])
class MA20Factor(FactorBase):
    name = "ma_20"
    category = "technical"
    description = "20日移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 取最近 n=20 个交易日的收盘价序列 [C₁, C₂, ..., C₂₀]\n"
        "2. 求和：S = C₁ + C₂ + ... + C₂₀\n"
        "3. 均值：MA(20) = S / 20\n"
        "公式：MA(n) = Σ(Closeᵢ) / n，i 从 t-n+1 到 t\n"
        "注：本实现调用 indicators.ma(df['close'], 20)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 20)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ma(20), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ma_60", aliases=["MA60", "ma60"])
class MA60Factor(FactorBase):
    name = "ma_60"
    category = "technical"
    description = "60日均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 取最近 n=60 个交易日的收盘价序列 [C₁, C₂, ..., C₆₀]\n"
        "2. 求和：S = C₁ + C₂ + ... + C₆₀\n"
        "3. 均值：MA(60) = S / 60\n"
        "公式：MA(n) = Σ(Closeᵢ) / n，i 从 t-n+1 到 t\n"
        "注：本实现调用 indicators.ma(df['close'], 60)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 60)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ma(60), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ma_120", aliases=["MA120", "ma120"])
class MA120Factor(FactorBase):
    name = "ma_120"
    category = "technical"
    description = "120日均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 取最近 n=120 个交易日的收盘价序列 [C₁, C₂, ..., C₁₂₀]\n"
        "2. 求和：S = C₁ + C₂ + ... + C₁₂₀\n"
        "3. 均值：MA(120) = S / 120\n"
        "公式：MA(n) = Σ(Closeᵢ) / n，i 从 t-n+1 到 t\n"
        "注：本实现调用 indicators.ma(df['close'], 120)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 120)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ma(120), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("a_ema_5", aliases=["ema_5"])
class EMA5Factor(FactorBase):
    name = "a_ema_5"
    category = "technical"
    description = "5日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 初始化：EMA(5)₁ = C₁（第一个值等于收盘价）\n"
        "2. 递推：EMA(5)ₜ = α × Cₜ + (1-α) × EMA(5)ₜ₋₁\n"
        "3. 平滑系数：α = 2 / (n+1) = 2 / (5+1) = 1/3\n"
        "公式：EMA(n) = α × Closeₜ + (1-α) × EMA(n)ₜ₋₁，其中 α = 2/(n+1)\n"
        "注：本实现调用 indicators.ema(df['close'], 5)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df["close"], 5)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ema(5), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ema_12", aliases=["EMA12", "ema12"])
class EMA12Factor(FactorBase):
    name = "ema_12"
    category = "technical"
    description = "12日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 初始化：EMA(12)₁ = C₁\n"
        "2. 递推：EMA(12)ₜ = α₁₂ × Cₜ + (1-α₁₂) × EMA(12)ₜ₋₁\n"
        "3. 平滑系数：α₁₂ = 2 / (12+1) = 2/13 ≈ 0.1538\n"
        "公式：EMA(n) = αₙ × Closeₜ + (1-αₙ) × EMA(n)ₜ₋₁，其中 αₙ = 2/(n+1)\n"
        "注：本实现调用 indicators.ema(df['close'], 12)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df["close"], 12)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ema(12), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ema_10", aliases=["EMA10", "ema10"])
class EMA10Factor(FactorBase):
    name = "ema_10"
    category = "technical"
    description = "10日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 初始化：EMA(10)₁ = C₁\n"
        "2. 递推：EMA(10)ₜ = α₁₀ × Cₜ + (1-α₁₀) × EMA(10)ₜ₋₁\n"
        "3. 平滑系数：α₁₀ = 2 / (10+1) = 2/11 ≈ 0.1818\n"
        "公式：EMA(n) = αₙ × Closeₜ + (1-αₙ) × EMA(n)ₜ₋₁，其中 αₙ = 2/(n+1)\n"
        "注：本实现调用 indicators.ema(df['close'], 10)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df["close"], 10)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ema(10), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ema_20", aliases=["EMA20", "ema20"])
class EMA20Factor(FactorBase):
    name = "ema_20"
    category = "technical"
    description = "20日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 初始化：EMA(20)₁ = C₁\n"
        "2. 递推：EMA(20)ₜ = α₂₀ × Cₜ + (1-α₂₀) × EMA(20)ₜ₋₁\n"
        "3. 平滑系数：α₂₀ = 2 / (20+1) = 2/21 ≈ 0.0952\n"
        "公式：EMA(n) = αₙ × Closeₜ + (1-αₙ) × EMA(n)ₜ₋₁，其中 αₙ = 2/(n+1)\n"
        "注：本实现调用 indicators.ema(df['close'], 20)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df["close"], 20)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ema(20), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ema_26", aliases=["EMA26", "ema26"])
class EMA26Factor(FactorBase):
    name = "ema_26"
    category = "technical"
    description = "26日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 初始化：EMA(26)₁ = C₁\n"
        "2. 递推：EMA(26)ₜ = α₂₆ × Cₜ + (1-α₂₆) × EMA(26)ₜ₋₁\n"
        "3. 平滑系数：α₂₆ = 2 / (26+1) = 2/27 ≈ 0.0741\n"
        "公式：EMA(n) = αₙ × Closeₜ + (1-αₙ) × EMA(n)ₜ₋₁，其中 αₙ = 2/(n+1)\n"
        "注：本实现调用 indicators.ema(df['close'], 26)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df["close"], 26)
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ema(26), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("macd", aliases=["MACD"])
class MACDFactor(FactorBase):
    name = "macd"
    category = "technical"
    status = "deprecated"
    description = "MACD指标"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 计算快速EMA：EMA(12)ₜ = α₁₂ × Closeₜ + (1-α₁₂) × EMA(12)ₜ₋₁，其中 α₁₂ = 2/(12+1) = 2/13\n"
        "2. 计算慢速EMA：EMA(26)ₜ = α₂₆ × Closeₜ + (1-α₂₆) × EMA(26)ₜ₋₁，其中 α₂₆ = 2/(26+1) = 2/27\n"
        "3. DIF = EMA(12) - EMA(26)\n"
        "4. DEA = α₉ × DIFₜ + (1-α₉) × DEAₜ₋₁，其中 α₉ = 2/(9+1) = 0.2\n"
        "5. MACD柱 = 2 × (DIF - DEA)\n"
        "公式：\n"
        "- DIF = EMA(12) - EMA(26)\n"
        "- DEA = α₉ × DIF + (1-α₉) × DEA₋₁，α₉ = 2/(9+1)\n"
        "- MACD = 2 × (DIF - DEA)\n"
        "注：本实现调用 indicators.macd(df['close'])"
    )

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.DataFrame()

        dif, dea, hist = macd(df["close"])
        result = pd.DataFrame({"macd_dif": dif, "macd_dea": dea, "macd_hist": hist})
        return _trim_result(result, count)


@FactorRegistry.register("rsi_6", aliases=["RSI6", "rsi6"])
class RSI6Factor(FactorBase):
    name = "rsi_6"
    category = "technical"
    description = "6日RSI"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 计算每日涨跌幅：Δₜ = Closeₜ - Closeₜ₋₁\n"
        "2. 分别计算 n=6 日内上涨、下跌幅度均值：\n"
        "   - AvgGain = Σ(max(Δᵢ, 0)) / 6，i 从 t-5 到 t\n"
        "   - AvgLoss = Σ(max(-Δᵢ, 0)) / 6，i 从 t-5 到 t\n"
        "3. RS = AvgGain / AvgLoss（或当 AvgLoss=0 时 RS=+∞）\n"
        "4. RSI = 100 - 100/(1+RS) = 100 × AvgGain / (AvgGain + AvgLoss)\n"
        "公式：RSI(n) = 100 × AvgGain / (AvgGain + AvgLoss)\n"
        "注：本实现调用 indicators.rsi(df['close'], 6)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df["close"], 6)
        return _trim_result(result, count)


@FactorRegistry.register("rsi_14", aliases=["RSI14", "rsi14"])
class RSI14Factor(FactorBase):
    name = "rsi_14"
    category = "technical"
    description = "14日RSI"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 计算每日涨跌幅：Δₜ = Closeₜ - Closeₜ₋₁\n"
        "2. 分别计算 n=14 日内上涨、下跌幅度均值：\n"
        "   - AvgGain = Σ(max(Δᵢ, 0)) / 14，i 从 t-13 到 t\n"
        "   - AvgLoss = Σ(max(-Δᵢ, 0)) / 14，i 从 t-13 到 t\n"
        "3. RS = AvgGain / AvgLoss（或当 AvgLoss=0 时 RS=+∞）\n"
        "4. RSI = 100 - 100/(1+RS) = 100 × AvgGain / (AvgGain + AvgLoss)\n"
        "公式：RSI(n) = 100 × AvgGain / (AvgGain + AvgLoss)\n"
        "注：本实现调用 indicators.rsi(df['close'], 14)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df["close"], 14)
        return _trim_result(result, count)


@FactorRegistry.register("kdj", aliases=["KDJ"])
class KDJFactor(FactorBase):
    name = "kdj"
    category = "technical"
    status = "deprecated"
    description = "KDJ指标"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 计算未成熟随机值 RSV = 100 × (Close - Lowₙ) / (Highₙ - Lowₙ)\n"
        "   其中 Lowₙ = 最近 n=9 日最低价，Highₙ = 最近 n=9 日最高价\n"
        "2. K = EWMA(RSV, α=1/3)，即 K = 2/3 × K₋₁ + 1/3 × RSV，K₀ = RSV₀\n"
        "3. D = EWMA(K, α=1/3)，即 D = 2/3 × D₋₁ + 1/3 × K，D₀ = K₀\n"
        "4. J = 3 × K - 2 × D\n"
        "公式：\n"
        "- RSV(n) = 100 × (C - Lₙ) / (Hₙ - Lₙ)\n"
        "- K = 2/3 × K₋₁ + 1/3 × RSV (K₀ = RSV₀)\n"
        "- D = 2/3 × D₋₁ + 1/3 × K (D₀ = K₀)\n"
        "- J = 3K - 2D\n"
        "注：本实现调用 indicators.kdj(df['high'], df['low'], df['close'])"
    )

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.DataFrame()

        k, d, j = kdj(df["high"], df["low"], df["close"])
        result = pd.DataFrame({"kdj_k": k, "kdj_d": d, "kdj_j": j})
        return _trim_result(result, count)


@FactorRegistry.register("boll", aliases=["BOLL"])
class BollFactor(FactorBase):
    name = "boll"
    category = "technical"
    description = "布林带"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 计算中轨（MA）：MA = ΣCᵢ / 20，i 从 t-19 到 t\n"
        "2. 计算标准差：σ = √(Σ(Cᵢ - MA)² / 20)，i 从 t-19 到 t\n"
        "3. 上轨 = MA + 2 × σ\n"
        "4. 下轨 = MA - 2 × σ\n"
        "公式：\n"
        "- MA(n) = Σ(Closeᵢ) / n\n"
        "- σ(n) = √(Σ(Closeᵢ - MA)² / n)\n"
        "- Upper = MA + k × σ（k=2）\n"
        "- Lower = MA - k × σ（k=2）\n"
        "注：本实现调用 indicators.boll(df['close'])"
    )

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.DataFrame()

        upper, mid, lower = boll(df["close"])
        result = pd.DataFrame(
            {"boll_upper": upper, "boll_mid": mid, "boll_lower": lower}
        )
        return _trim_result(result, count)


@FactorRegistry.register("atr_14", aliases=["ATR14", "atr14"])
class ATR14Factor(FactorBase):
    name = "atr_14"
    category = "technical"
    status = "deprecated"
    description = "14日平均真实波幅"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 计算真实波幅 TRₜ = max(Hₜ - Lₜ, |Hₜ - Cₜ₋₁|, |Lₜ - Cₜ₋₁|)\n"
        "   - Hₜ：当日最高价，Lₜ：当日最低价，Cₜ₋₁：前一日收盘价\n"
        "2. 计算14日ATR：ATR(14) = ΣTRᵢ / 14，i 从 t-13 到 t\n"
        "公式：\n"
        "- TRₜ = max(Hₜ - Lₜ, |Hₜ - Cₜ₋₁|, |Lₜ - Cₜ₋₁|)\n"
        "- ATR(n) = Σ(TRᵢ) / n\n"
        "注：本实现调用 indicators.atr(df['high'], df['low'], df['close'], 14)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df["high"], df["low"], df["close"], 14)
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down", aliases=["AROON_DOWN", "aroon_down"])
class AroonDownFactor(FactorBase):
    name = "aroon_down"
    category = "technical"
    status = "deprecated"
    description = "阿隆下降指标"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：\n"
        "1. 确定窗口期 n=25 个交易日\n"
        "2. 在最近25日内找到最低价的位置索引：argmin(Lowᵢ)\n"
        "3. 计算距今天数：Days_since_low = n - 1 - argmin(Lowᵢ)\n"
        "4. Aroon下降 = (n - Days_since_low) / n × 100 = (n - (n-1-argmin)) / n × 100\n"
        "公式：Aroon_Down(n) = (n - Days_since_low) / n × 100\n"
        "其中 Days_since_low = n - 1 - argmin(Lowᵢ)，i 从 t-n+1 到 t\n"
        "注：本实现 rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df["low"].rolling(window=window)
        result = (
            (
                window
                - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)
            )
            / window
            * 100
        )
        return _trim_result(result, count)


# (已删除) _cci 函数统一使用 indicators.cci，此处定义未在 technical.py 中被调用，故移除
# def _cci(high, low, close, window):
#     tp = (high + low + close) / 3
#     tp_mean = tp.rolling(window=window).mean()
#     tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
#     return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))


# =============================================================================
# MAC5~MAC120: SMA/close 比值 (商业数据源标准，与 batch compute 一致)
# =============================================================================


@FactorRegistry.register("MAC5", aliases=["mac5"])
class MAC5Factor(FactorBase):
    name = "MAC5"
    category = "technical"
    description = "收盘价与5日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算5日简单移动平均：SMA(5) = ΣCᵢ / 5，i 从 t-4 到 t\n"
        "2. 计算比值：MAC(5) = SMA(5) / Cₜ\n"
        "公式：MAC(n) = SMA(n) / Closeₜ = (ΣCᵢ / n) / Cₜ，i 从 t-n+1 到 t\n"
        "注：本实现 df['close'].rolling(5, min_periods=5).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma5 = df["close"].rolling(5, min_periods=5).mean()
        result = safe_divide(ma5, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.mac(5), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("MAC10", aliases=["mac10"])
class MAC10Factor(FactorBase):
    name = "MAC10"
    category = "technical"
    description = "收盘价与10日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算10日简单移动平均：SMA(10) = ΣCᵢ / 10，i 从 t-9 到 t\n"
        "2. 计算比值：MAC(10) = SMA(10) / Cₜ\n"
        "公式：MAC(n) = SMA(n) / Closeₜ = (ΣCᵢ / n) / Cₜ，i 从 t-n+1 到 t\n"
        "注：本实现 df['close'].rolling(10, min_periods=10).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma10 = df["close"].rolling(10, min_periods=10).mean()
        result = safe_divide(ma10, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.mac(10), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("MAC20", aliases=["mac20"])
class MAC20Factor(FactorBase):
    name = "MAC20"
    category = "technical"
    description = "收盘价与20日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算20日简单移动平均：SMA(20) = ΣCᵢ / 20，i 从 t-19 到 t\n"
        "2. 计算比值：MAC(20) = SMA(20) / Cₜ\n"
        "公式：MAC(n) = SMA(n) / Closeₜ = (ΣCᵢ / n) / Cₜ，i 从 t-n+1 到 t\n"
        "注：本实现 df['close'].rolling(20, min_periods=20).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = df["close"].rolling(20, min_periods=20).mean()
        result = safe_divide(ma20, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.mac(20), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("MAC60", aliases=["mac60"])
class MAC60Factor(FactorBase):
    name = "MAC60"
    category = "technical"
    description = "收盘价与60日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算60日简单移动平均：SMA(60) = ΣCᵢ / 60，i 从 t-59 到 t\n"
        "2. 计算比值：MAC(60) = SMA(60) / Cₜ\n"
        "公式：MAC(n) = SMA(n) / Closeₜ = (ΣCᵢ / n) / Cₜ，i 从 t-n+1 到 t\n"
        "注：本实现 df['close'].rolling(60, min_periods=60).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma60 = df["close"].rolling(60, min_periods=60).mean()
        result = safe_divide(ma60, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.mac(60), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("MAC120", aliases=["mac120"])
class MAC120Factor(FactorBase):
    name = "MAC120"
    category = "technical"
    description = "收盘价与120日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算120日简单移动平均：SMA(120) = ΣCᵢ / 120，i 从 t-119 到 t\n"
        "2. 计算比值：MAC(120) = SMA(120) / Cₜ\n"
        "公式：MAC(n) = SMA(n) / Closeₜ = (ΣCᵢ / n) / Cₜ，i 从 t-n+1 到 t\n"
        "注：本实现 df['close'].rolling(120, min_periods=120).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma120 = df["close"].rolling(120, min_periods=120).mean()
        result = safe_divide(ma120, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.mac(120), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "average_share_turnover_annual", aliases=["AVERAGE_SHARE_TURNOVER_ANNUAL"]
)
class AverageShareTurnoverAnnualFactor(FactorBase):
    name = "average_share_turnover_annual"
    category = "technical"
    description = "年均换手率"
    detail = (
        "数据来源：日线行情数据中的换手率（turnover_rate）。\n"
        "构造/计算方法：\n"
        "1. 取最近 n=240 个交易日的日换手率序列 [TR₁, TR₂, ..., TR₂₄₀]\n"
        "2. 计算滚动均值：AvgTurnover = ΣTRᵢ / 240\n"
        "公式：Average_Annual_Turnover = Σ(turnover_rateᵢ) / 240，i 从 t-239 到 t\n"
        "注：本实现 df['turnover_rate'].rolling(window=240).mean()"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取240天数据用于warmup
        fetch_count = max(count + 240, 490) if count else 490
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)
        result = df["turnover_rate"].rolling(window=240).mean()
        return _trim_result(result, count)


@FactorRegistry.register("share_turnover_monthly", aliases=["SHARE_TURNOVER_MONTHLY"])
class ShareTurnoverMonthlyFactor(FactorBase):
    name = "share_turnover_monthly"
    category = "technical"
    description = "月均换手率"
    detail = (
        "数据来源：日线行情数据中的换手率（turnover_rate）。\n"
        "构造/计算方法：\n"
        "1. 取最近 n=21 个交易日的日换手率序列 [TR₁, TR₂, ..., TR₂₁]\n"
        "2. 计算滚动均值：AvgTurnover = ΣTRᵢ / 21\n"
        "公式：Average_Monthly_Turnover = Σ(turnover_rateᵢ) / 21，i 从 t-20 到 t\n"
        "注：本实现 df['turnover_rate'].rolling(window=21).mean()"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)
        result = df["turnover_rate"].rolling(window=21).mean()
        return _trim_result(result, count)


@FactorRegistry.register("boll_up", aliases=["BOLL_UP"])
class BollUpFactor(FactorBase):
    name = "boll_up"
    category = "technical"
    description = "布林带上轨 (boll 因子的子列引用)"
    detail = (
        "数据来源：基于boll因子的计算结果。\n"
        "构造/计算方法：\n"
        "1. 计算中轨：MA = ΣCᵢ / 20\n"
        "2. 计算标准差：σ = √(Σ(Cᵢ - MA)² / 20)\n"
        "3. 上轨 = MA + 2 × σ\n"
        "公式：Boll_Upper = MA(20) + 2 × σ(20)\n"
        "注：本实现直接引用 boll 因子的 boll_upper 列"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get_or_none("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if result_df.empty:
            return pd.Series(dtype=float)
        return result_df["boll_upper"]


@FactorRegistry.register("boll_down", aliases=["BOLL_DOWN"])
class BollDownFactor(FactorBase):
    name = "boll_down"
    category = "technical"
    description = "布林带下轨 (boll 因子的子列引用)"
    detail = (
        "数据来源：基于boll因子的计算结果。\n"
        "构造/计算方法：\n"
        "1. 计算中轨：MA = ΣCᵢ / 20\n"
        "2. 计算标准差：σ = √(Σ(Cᵢ - MA)² / 20)\n"
        "3. 下轨 = MA - 2 × σ\n"
        "公式：Boll_Lower = MA(20) - 2 × σ(20)\n"
        "注：本实现直接引用 boll 因子的 boll_lower 列"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get_or_none("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if result_df.empty:
            return pd.Series(dtype=float)
        return result_df["boll_lower"]


@FactorRegistry.register("atr_6", aliases=["ATR6", "atr6"])
class ATR6Factor(FactorBase):
    name = "atr_6"
    category = "technical"
    status = "deprecated"
    description = "6日ATR"
    detail = (
        "数据来源：日线行情数据中的最高价（high）、最低价（low）、收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算真实波幅 TRₜ = max(Hₜ - Lₜ, |Hₜ - Cₜ₋₁|, |Lₜ - Cₜ₋₁|)\n"
        "2. 计算6日ATR：ATR(6) = ΣTRᵢ / 6，i 从 t-5 到 t\n"
        "公式：\n"
        "- TRₜ = max(Hₜ - Lₜ, |Hₜ - Cₜ₋₁|, |Lₜ - Cₜ₋₁|)\n"
        "- ATR(n) = Σ(TRᵢ) / n\n"
        "注：本实现调用 indicators.atr(df['high'], df['low'], df['close'], 6)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df["high"], df["low"], df["close"], 6)
        return _trim_result(result, count)


@FactorRegistry.register("boll_width", aliases=["BOLL_WIDTH"])
class BollWidthFactor(FactorBase):
    name = "boll_width"
    category = "technical"
    description = "布林带宽度"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算中轨：MA = ΣCᵢ / 20，i 从 t-19 到 t\n"
        "2. 计算标准差：σ = √(Σ(Cᵢ - MA)² / 20)\n"
        "3. 上轨 = MA + 2 × σ，下轨 = MA - 2 × σ\n"
        "4. 带宽 = 上轨 - 下轨（绝对差值）\n"
        "公式：Boll_Width = (Upper - Lower) = 4 × σ（窗口20，倍数2）\n"
        "注：本实现调用 indicators.boll_width(df['close'], window=20, num_std=2.0, relative=False)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = boll_width(df["close"], window=20, num_std=2.0, relative=False)
        return _trim_result(result, count)


@FactorRegistry.register("vol_ratio", aliases=["VOL_RATIO"])
class VolRatioFactor(FactorBase):
    name = "vol_ratio"
    category = "technical"
    description = "成交量比率"
    detail = (
        "数据来源：日线行情数据中的成交量（volume）。\n"
        "构造/计算方法：\n"
        "1. 计算5日成交量均值：Vol_MA = ΣVᵢ / 5，i 从 t-4 到 t\n"
        "2. 计算比值：Vol_Ratio = Vₜ / Vol_MA\n"
        "公式：Vol_Ratio = Volumeₜ / MA(Volume, 5)\n"
        "注：本实现 df['volume'] / df['volume'].rolling(window=5).mean()"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 5
        vol_ma = df["volume"].rolling(window=window).mean()
        result = safe_divide(df["volume"], vol_ma)
        return _trim_result(result, count)


@FactorRegistry.register("vwap", aliases=["VWAP"])
class VWAPFactor(FactorBase):
    name = "vwap"
    category = "technical"
    description = "成交量加权平均价"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）和成交量（volume）。\n"
        "构造/计算方法：\n"
        "1. 计算当日成交金额：CVol = Closeₜ × Volumeₜ\n"
        "2. 计算20日成交金额之和：ΣCVolᵢ = Σ(Closeᵢ × Volumeᵢ)，i 从 t-19 到 t\n"
        "3. 计算20日成交量之和：ΣVolumeᵢ，i 从 t-19 到 t\n"
        "4. VWAP = Σ(Closeᵢ × Volumeᵢ) / ΣVolumeᵢ\n"
        "公式：VWAP(n) = Σ(Closeᵢ × Volumeᵢ) / ΣVolumeᵢ，i 从 t-n+1 到 t\n"
        "注：本实现 (df['close'] * df['volume']).rolling(window=20).sum() / df['volume'].rolling(window=20).sum()"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        cv = df["close"] * df["volume"]
        vol_sum = df["volume"].rolling(window=window).sum()
        result = safe_divide(cv.rolling(window=window).sum(), vol_sum)
        return _trim_result(result, count)


@FactorRegistry.register("amount_ratio", aliases=["AMOUNT_RATIO"])
class AmountRatioFactor(FactorBase):
    name = "amount_ratio"
    category = "technical"
    description = "成交额比率"
    detail = (
        "数据来源：日线行情数据中的成交额（amount），若缺失则使用成交量（volume）。\n"
        "构造/计算方法：\n"
        "1. 若存在 amount 字段：\n"
        "   - 计算5日成交额均值：Amount_MA = ΣAmountᵢ / 5\n"
        "   - 比值 = Amountₜ / Amount_MA\n"
        "2. 若 amount 缺失但存在 volume 字段：\n"
        "   - 计算5日成交量均值：Vol_MA = ΣVolumeᵢ / 5\n"
        "   - 比值 = Volumeₜ / Vol_MA\n"
        "公式：Amount_Ratio = Dataₜ / MA(Data, 5)\n"
        "注：本实现若 amount 存在则用 amount，否则降级为 volume"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if "amount" not in df.columns:
            logger.warning(
                "amount_ratio: 'amount' column missing, fallback to volume. symbol=%s",
                symbol,
            )
            if "volume" not in df.columns:
                return pd.Series(dtype=float)
            vol_ma = df["volume"].rolling(window=5).mean()
            result = safe_divide(df["volume"], vol_ma)
        else:
            amount_ma = df["amount"].rolling(window=5).mean()
            result = safe_divide(df["amount"], amount_ma)
        return _trim_result(result, count)


# =============================================================================
# ROC变动速率（统一使用 indicators.roc）
# =============================================================================


@FactorRegistry.register("roc_6", aliases=["ROC6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "technical"
    status = "deprecated"
    description = "6日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=6 日前收盘价 Cₜ₋₆\n"
        "2. 计算变动速率：ROC = (Cₜ / Cₜ₋₆ - 1) × 100\n"
        "公式：ROC(n) = (Closeₜ / Closeₜ₋ₙ - 1) × 100\n"
        "注：本实现调用 indicators.roc(df['close'], 6)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df["close"], 6)
        return _trim_result(result, count)


@FactorRegistry.register("roc_10", aliases=["ROC_10"])
class ROC10Factor(FactorBase):
    name = "roc_10"
    category = "technical"
    status = "deprecated"
    description = "10日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=10 日前收盘价 Cₜ₋₁₀\n"
        "2. 计算变动速率：ROC = (Cₜ / Cₜ₋₁₀ - 1) × 100\n"
        "公式：ROC(n) = (Closeₜ / Closeₜ₋ₙ - 1) × 100\n"
        "注：本实现调用 indicators.roc(df['close'], 10)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df["close"], 10)
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "technical"
    status = "deprecated"
    description = "12日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=12 日前收盘价 Cₜ₋₁₂\n"
        "2. 计算变动速率：ROC = (Cₜ / Cₜ₋₁₂ - 1) × 100\n"
        "公式：ROC(n) = (Closeₜ / Closeₜ₋ₙ - 1) × 100\n"
        "注：本实现调用 indicators.roc(df['close'], 12)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df["close"], 12)
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "technical"
    status = "deprecated"
    description = "20日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=20 日前收盘价 Cₜ₋₂₀\n"
        "2. 计算变动速率：ROC = (Cₜ / Cₜ₋₂₀ - 1) × 100\n"
        "公式：ROC(n) = (Closeₜ / Closeₜ₋ₙ - 1) × 100\n"
        "注：本实现调用 indicators.roc(df['close'], 20)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df["close"], 20)
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "technical"
    status = "deprecated"
    description = "60日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=60 日前收盘价 Cₜ₋₆₀\n"
        "2. 计算变动速率：ROC = (Cₜ / Cₜ₋₆₀ - 1) × 100\n"
        "公式：ROC(n) = (Closeₜ / Closeₜ₋ₙ - 1) × 100\n"
        "注：本实现调用 indicators.roc(df['close'], 60)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df["close"], 60)
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "technical"
    status = "deprecated"
    description = "120日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=120 日前收盘价 Cₜ₋₁₂₀\n"
        "2. 计算变动速率：ROC = (Cₜ / Cₜ₋₁₂₀ - 1) × 100\n"
        "公式：ROC(n) = (Closeₜ / Closeₜ₋ₙ - 1) × 100\n"
        "注：本实现调用 indicators.roc(df['close'], 120)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df["close"], 120)
        return _trim_result(result, count)


# =============================================================================
# BIAS乖离率
# =============================================================================


@FactorRegistry.register("bias_5", aliases=["BIAS5"])
class BIAS5Factor(FactorBase):
    name = "bias_5"
    category = "technical"
    description = "5日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算5日均线：MA(5) = ΣCᵢ / 5，i 从 t-4 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(5)) / MA(5) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 5)) / ma(df['close'], 5) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 5)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_10", aliases=["BIAS10"])
class BIAS10Factor(FactorBase):
    name = "bias_10"
    category = "technical"
    description = "10日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算10日均线：MA(10) = ΣCᵢ / 10，i 从 t-9 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(10)) / MA(10) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 10)) / ma(df['close'], 10) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 10)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_20", aliases=["BIAS20"])
class BIAS20Factor(FactorBase):
    name = "bias_20"
    category = "technical"
    description = "20日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算20日均线：MA(20) = ΣCᵢ / 20，i 从 t-19 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(20)) / MA(20) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 20)) / ma(df['close'], 20) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 20)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_60", aliases=["BIAS60"])
class BIAS60Factor(FactorBase):
    name = "bias_60"
    category = "technical"
    description = "60日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算60日均线：MA(60) = ΣCᵢ / 60，i 从 t-59 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(60)) / MA(60) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 60)) / ma(df['close'], 60) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 60)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_6", aliases=["BIAS6"])
class BIAS6Factor(FactorBase):
    name = "bias_6"
    category = "technical"
    description = "6日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算6日均线：MA(6) = ΣCᵢ / 6，i 从 t-5 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(6)) / MA(6) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 6)) / ma(df['close'], 6) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 6)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_12", aliases=["BIAS12"])
class BIAS12Factor(FactorBase):
    name = "bias_12"
    category = "technical"
    description = "12日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算12日均线：MA(12) = ΣCᵢ / 12，i 从 t-11 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(12)) / MA(12) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 12)) / ma(df['close'], 12) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 12)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_24", aliases=["BIAS24"])
class BIAS24Factor(FactorBase):
    name = "bias_24"
    category = "technical"
    description = "24日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算24日均线：MA(24) = ΣCᵢ / 24，i 从 t-23 到 t\n"
        "2. 计算乖离率：BIAS = (Cₜ - MA(24)) / MA(24) × 100\n"
        "公式：BIAS(n) = (Closeₜ - MA(n)) / MA(n) × 100\n"
        "注：本实现 (df['close'] - ma(df['close'], 24)) / ma(df['close'], 24) * 100"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df["close"], 24)
        result = safe_divide(df["close"] - ma_val, ma_val) * 100
        return _trim_result(result, count)


# =============================================================================
# Momentum动量
# =============================================================================


@FactorRegistry.register("momentum_10", aliases=["MOMENTUM10"])
class Momentum10Factor(FactorBase):
    name = "momentum_10"
    category = "technical"
    description = "10日动量"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 获取当日收盘价 Cₜ 和 n=10 日前收盘价 Cₜ₋₁₀\n"
        "2. 计算动量：Momentum = Cₜ - Cₜ₋₁₀\n"
        "公式：Momentum(n) = Closeₜ - Closeₜ₋ₙ\n"
        "注：本实现调用 indicators.momentum(df['close'], 10)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = momentum(df["close"], 10)
        return _trim_result(result, count)


# =============================================================================
# EMAC 均线比值因子
# =============================================================================


@FactorRegistry.register("emac_5", aliases=["EMA5", "EMAC5", "ema5"])
class EMAC5Factor(FactorBase):
    name = "emac_5"
    category = "technical"
    description = "收盘价与5日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(5)：EMAₜ = α₅ × Cₜ + (1-α₅) × EMAₜ₋₁，α₅ = 2/(5+1) = 1/3\n"
        "2. 计算比值：EMAC(5) = EMA(5) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=5, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema5 = df["close"].ewm(span=5, adjust=False).mean()
        result = safe_divide(ema5, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(5), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("emac_10", aliases=["EMAC10"])
class EMAC10Factor(FactorBase):
    name = "emac_10"
    category = "technical"
    description = "收盘价与10日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(10)：EMAₜ = α₁₀ × Cₜ + (1-α₁₀) × EMAₜ₋₁，α₁₀ = 2/(10+1) = 2/11\n"
        "2. 计算比值：EMAC(10) = EMA(10) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=10, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema10 = df["close"].ewm(span=10, adjust=False).mean()
        result = safe_divide(ema10, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(10), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("emac_12", aliases=["EMAC12"])
class EMAC12Factor(FactorBase):
    name = "emac_12"
    category = "technical"
    description = "收盘价与12日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(12)：EMAₜ = α₁₂ × Cₜ + (1-α₁₂) × EMAₜ₋₁，α₁₂ = 2/(12+1) = 2/13\n"
        "2. 计算比值：EMAC(12) = EMA(12) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=12, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        result = safe_divide(ema12, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(12), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("emac_20", aliases=["EMAC20"])
class EMAC20Factor(FactorBase):
    name = "emac_20"
    category = "technical"
    description = "收盘价与20日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(20)：EMAₜ = α₂₀ × Cₜ + (1-α₂₀) × EMAₜ₋₁，α₂₀ = 2/(20+1) = 2/21\n"
        "2. 计算比值：EMAC(20) = EMA(20) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=20, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema20 = df["close"].ewm(span=20, adjust=False).mean()
        result = safe_divide(ema20, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(20), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("emac_26", aliases=["EMAC26"])
class EMAC26Factor(FactorBase):
    name = "emac_26"
    category = "technical"
    description = "收盘价与26日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(26)：EMAₜ = α₂₆ × Cₜ + (1-α₂₆) × EMAₜ₋₁，α₂₆ = 2/(26+1) = 2/27\n"
        "2. 计算比值：EMAC(26) = EMA(26) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=26, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        result = safe_divide(ema26, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(26), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("emac_120", aliases=["EMAC120"])
class EMAC120Factor(FactorBase):
    name = "emac_120"
    category = "technical"
    description = "收盘价与120日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(120)：EMAₜ = α₁₂₀ × Cₜ + (1-α₁₂₀) × EMAₜ₋₁，α₁₂₀ = 2/(120+1) = 2/121\n"
        "2. 计算比值：EMAC(120) = EMA(120) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=120, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema120 = df["close"].ewm(span=120, adjust=False).mean()
        result = safe_divide(ema120, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(120), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("emac_60", aliases=["EMAC60"])
class EMAC60Factor(FactorBase):
    name = "emac_60"
    category = "technical"
    description = "收盘价与60日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。\n"
        "构造/计算方法：\n"
        "1. 计算EMA(60)：EMAₜ = α₆₀ × Cₜ + (1-α₆₀) × EMAₜ₋₁，α₆₀ = 2/(60+1) = 2/61\n"
        "2. 计算比值：EMAC(60) = EMA(60) / Cₜ\n"
        "公式：EMAC(n) = EMA(n) / Closeₜ\n"
        "注：本实现 df['close'].ewm(span=60, adjust=False).mean() / df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema60 = df["close"].ewm(span=60, adjust=False).mean()
        result = safe_divide(ema60, df["close"])
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.emac(60), ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# MACDC MACD柱状图变化
# =============================================================================


@FactorRegistry.register("macdc", aliases=["MACDC"])
class MACDCFactor(FactorBase):
    name = "macdc"
    category = "technical"
    status = "deprecated"
    description = "MACD柱状图 / 收盘价 (商业平台标准)"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。\n"
        "构造/计算方法：\n"
        "1. 计算DIF：DIF = EMA(12) - EMA(26)\n"
        "   - EMA(12)ₜ = α₁₂ × Cₜ + (1-α₁₂) × EMA(12)ₜ₋₁，α₁₂ = 2/13\n"
        "   - EMA(26)ₜ = α₂₆ × Cₜ + (1-α₂₆) × EMA(26)ₜ₋₁，α₂₆ = 2/27\n"
        "2. 计算DEA：DEA = α₉ × DIFₜ + (1-α₉) × DEAₜ₋₁，α₉ = 2/10 = 0.2\n"
        "3. 计算MACD柱：Hist = (DIF - DEA) × 2\n"
        "4. 标准化：MACDC = Hist / Cₜ\n"
        "公式：MACDC = (DIF - DEA) × 2 / Closeₜ\n"
        "注：本实现 macd(df['close'])后取hist列除以df['close']"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        _dif, _dea, hist = macd(df["close"])
        result = safe_divide(hist, df["close"])
        return _trim_result(result, count)


@FactorRegistry.register("boll_pct_b", aliases=["BOLL_PCT_B", "percent_b", "pct_b"])
class BollPctBFactor(FactorBase):
    name = "boll_pct_b"
    category = "technical"
    description = "布林带 %B 指标 = (收盘价 - 下轨) / (上轨 - 下轨)"
    detail = (
        "数据来源：通过 boll 因子获取布林带上下轨。\n"
        "构造/计算方法：\n"
        "1. 获取布林带上轨（boll_upper）和下轨（boll_lower）\n"
        "2. %B = (Close - Lower) / (Upper - Lower)\n"
        "公式：%B = (Cₜ - Boll_Lowerₜ) / (Boll_Upperₜ - Boll_Lowerₜ)\n"
        "经济含义：%B 表示收盘价在布林带中的位置，%B=0 在下轨，%B=0.5 在中轨，%B=1 在上轨\n"
        "符号处理/解读：%B > 1 表示价格突破上轨，%B < 0 表示价格跌破下轨\n"
        "缺失处理：依赖 boll 因子，boll 因子缺失时返回空 float Series\n"
        "使用场景/局限：用于识别超买超卖区域和趋势强度\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get_or_none("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if (
            result_df.empty
            or "boll_upper" not in result_df.columns
            or "boll_lower" not in result_df.columns
        ):
            return pd.Series(dtype=float)
        upper = result_df["boll_upper"]
        lower = result_df["boll_lower"]
        close = self._get_close(symbol, end_date, result_df.index)
        if close is None:
            return pd.Series(dtype=float)
        common_idx = close.index.intersection(upper.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)
        return safe_divide(
            close.loc[common_idx] - lower.loc[common_idx],
            upper.loc[common_idx] - lower.loc[common_idx],
        )

    def _get_close(self, symbol: str, end_date: str | None, index) -> pd.Series | None:
        count = len(index) + 50
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count, adjust="qfq"
        )
        if df.empty:
            return None
        return df["close"].reindex(index)


@FactorRegistry.register("distance_to_high_60", aliases=["DTH_60"])
class DistanceToHigh60Factor(FactorBase):
    name = "distance_to_high_60"
    category = "technical"
    description = "距60日高点的归一化距离: 1 - (hhv(60)-close)/hhv(60)"
    detail = (
        "数据来源：日线行情 (stock_daily: high, close)\n"
        "构造/计算方法：\n"
        "1. 计算60日最高价：hhv = rolling_max(high, 60)\n"
        "2. 计算距高点距离：dist = 1 - (hhv - close) / (hhv + 1e-12)\n"
        "注：分母加1e-12防止除零\n"
        "经济含义：衡量当前收盘价距60日最高点的相对位置。\n"
        "值越接近1表示价格越接近60日高点（突破在即），\n"
        "值越小表示价格离高点越远（仍在低位蓄力）\n"
        "符号处理/解读：取值(0, 1]，>0.85视为接近突破区间（距高点<15%），\n"
        "<0.70表示距离较远\n"
        "缺失处理：至少需要前60笔数据才能计算首个有效值，不足时返回NaN\n"
        "使用场景/局限：用于突破类策略的过滤条件，\n"
        "确保入场信号发生在价格接近区间高点的位置"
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

        hhv = df["high"].rolling(60).max()
        result = 1.0 - (hhv - df["close"]) / (hhv + 1e-12)
        return _trim_result(result, count)
