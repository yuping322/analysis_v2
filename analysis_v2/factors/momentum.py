"""
动量因子模块

本文件汇总了与价格动量和趋势相关的因子，category="momentum"。

包含的子类别：
- Aroon 指标：识别趋势变化和强度
- 梅斯线（MASS）：衡量趋势反转的可能性
- 截面排名：相对强弱比较
- CCI 顺势指标：识别超买超卖
- CR 指标：中间意愿指标
- BBI 多空指标：判断多空力量
- 力道指标：衡量买卖力量
- 价格位置：当前价格在历史区间的位置
- 线性回归斜率：识别趋势方向
- 价量趋势：结合价格和成交量的动量
- 量价因子：成交量驱动的动量
- TRIX：三重指数平滑移动平均

共性数据与使用注意：
- 所有因子均基于前复权的日K线OHLCV数据
- 动量类因子通常具有趋势跟踪特性，适合与均值回归因子组合使用
- 参数敏感性较高，需要针对不同市场环境进行调整
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.field_mapping import require_columns
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


def _safe_ema(series, span):
    """Compute EMA with span."""
    return series.ewm(span=span, adjust=False).mean()


# =============================================================================
# Aroon指标
# =============================================================================


@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    status = "deprecated"
    description = "Aroon指标上轨，N=25"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high）\n"
        "构造/计算方法：\n"
        "1. AroonUp(N=25): = ((N - 距上次最高价天数) / N) × 100\n"
        "2. 遍历窗口内数据，找到最高价对应的索引位置\n"
        "3. DaysSinceHigh = 窗口长度 - 最高价索引\n"
        "4. AroonUp = (N - DaysSinceHigh) / N × 100\n"
        "注：本实现使用 df['high'].rolling().apply(lambda x: (N-1)-np.argmax(x))\n"
        "经济含义：衡量价格创25日新高的速度，数值越高上升趋势越强\n"
        "符号处理/解读：数值越大表示趋势越强，通常大于70视为趋势确认\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：趋势跟踪指标，震荡市中易产生虚假信号\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df["high"].rolling(window=window)
        result = (
            (
                window
                - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)
            )
            / window
            * 100
        )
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        aroon_up, _ = ctx.aroon(25)
        return vec_to_wide(aroon_up, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("aroon_down_25", aliases=["AROON_DOWN_25", "aroon_down_25"])
class AroonDown25Factor(FactorBase):
    name = "aroon_down_25"
    category = "momentum"
    status = "deprecated"
    description = "Aroon指标下轨，N=25"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（low）\n"
        "构造/计算方法：\n"
        "1. AroonDown(N=25): = ((N - 距上次最低价天数) / N) × 100\n"
        "2. 遍历窗口内数据，找到最低价对应的索引位置\n"
        "3. DaysSinceLow = 窗口长度 - 最低价索引\n"
        "4. AroonDown = (N - DaysSinceLow) / N × 100\n"
        "注：本实现使用 df['low'].rolling().apply(lambda x: (N-1)-np.argmin(x))\n"
        "经济含义：衡量价格创25日新低的速度，数值越高下降趋势越强\n"
        "符号处理/解读：数值越大表示下跌趋势越明确，需结合上轨综合判断\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：趋势跟踪指标，震荡市中易产生虚假信号\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        _, aroon_down = ctx.aroon(25)
        return vec_to_wide(aroon_down, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# 梅斯线
# =============================================================================


@FactorRegistry.register("mass", aliases=["MASS"])
class MASSFactor(FactorBase):
    name = "mass"
    category = "momentum"
    status = "deprecated"
    description = "梅斯线 = MASS(N1=9, N2=9, M=25)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low）\n"
        "构造/计算方法：\n"
        "1. 波幅 = High - Low\n"
        "2. EMA1 = EMA(波幅, span=9)\n"
        "3. EMA2 = EMA(波幅, span=9)  — EMA(EMA(波幅,9),9)\n"
        "4. 比值 = EMA1 / EMA2\n"
        "5. MASS = Σ比值 (25日滚动求和)\n"
        "公式：MASS = Σ(EMA(High-Low, 9) / EMA(EMA(High-Low, 9), 9), 25)\n"
        "经济含义：衡量价格波动区间是否急剧放大，用于识别潜在的趋势反转\n"
        "符号处理/解读：MASS值急剧升高（突破27）预示反转可能，高位回落为确认信号\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：反转预警指标，误报率较高，需结合其他指标确认\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        n1, n2, m = 9, 9, 25
        ema1 = _safe_ema(df["high"] - df["low"], n1)
        ema2 = _safe_ema(ema1, n2)
        ratio = safe_divide(ema1, ema2, fill_value=0)
        result = ratio.rolling(window=m).sum()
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.mass(25, 9)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# 排名
# =============================================================================


@FactorRegistry.register("rank_1m", aliases=["RANK_1M", "Rank1M"])
class Rank1mFactor(FactorBase):
    name = "rank_1m"
    category = "momentum"
    description = (
        "截面排名：过去20日收益率在所有股票中的百分位（反转，数值越低动量越强）"
    )
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取多只股票前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 计算20日收益率：Ret20_t = Close_t / Close_{t-20} - 1\n"
        "2. 在每个交易日的横截面上（全市场股票），对 Ret20 计算百分位排名 pct_rank\n"
        "3. Rank1M = 1 - pct_rank（反转：收益率越高，pct_rank 越接近1，"
        "Rank1M 越接近0）\n"
        "注：与 factors/batch_compute/panel_compute.py 的向量化实现（1 - groupby(date).rank(pct=True)）"
        "口径一致\n"
        "经济含义：横截面动量强度的反转排名，衡量当前动量在全市场的相对位置\n"
        "符号处理/解读：数值越低表示动量越强（收益率排名越靠前）；数值越高表示动量越弱\n"
        "缺失处理：数据不足或缺失时对应股票在该日无值\n"
        "使用场景/局限：横截面排名因子，需配合全市场股票池使用；单只股票无法计算"
        "（见 compute() 的 NotImplementedError）\n"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 50, 300)
        df = self.data_source.get_stock_daily(
            symbols, start_date=None, end_date=end_date, count=fetch_count
        )
        if isinstance(df, dict):
            dfs = [
                v for v in df.values() if isinstance(v, pd.DataFrame) and not v.empty
            ]
            daily = pd.concat(dfs) if dfs else pd.DataFrame()
        else:
            daily = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        if daily.empty:
            return pd.DataFrame()
        # parquet 读出的 date 列是 str（session_cache 经 DuckDB 读 parquet
        # 不做类型推断，保留原始字符串），把它一次性转成 datetime 后再与
        # Timestamp 比较，避免 ``str >= Timestamp`` 抛 TypeError。
        if "date" in daily.columns and not pd.api.types.is_datetime64_any_dtype(
            daily["date"]
        ):
            daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        daily["_ret_20d"] = daily.groupby("symbol")["close"].transform(
            lambda x: x.pct_change(20)
        )
        if start_date:
            daily = daily[daily["date"] >= pd.Timestamp(start_date)]
        if daily.empty:
            return pd.DataFrame()
        daily["_rank"] = 1 - daily.groupby("date")["_ret_20d"].rank(
            pct=True, ascending=True
        )
        # dropna=False：热身期（不足20日历史）全 NaN 的日期也要保留一行，
        # 否则 pivot_table 默认会静默丢弃这些日期，破坏"区间内每个交易日
        # 一行"的面板契约。
        result = daily.pivot_table(
            index="date", columns="symbol", values="_rank", aggfunc="last", dropna=False
        )
        result.index = pd.to_datetime(result.index)
        return result

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        msg = (
            "Rank1M 需要横截面排名，单只股票无法计算。"
            " 请使用 compute_batch(symbols=[...]) 获取全市场横截面排名。"
            " 公式: 1 − cross_sectional_percentile_rank(close/close.shift(20) − 1)"
        )
        raise NotImplementedError(
            msg
        )


# =============================================================================
# CCI 顺势指标
# =============================================================================

# CCI 函数统一使用 indicators.cci，替换本地重复定义
from ..indicators import cci as _cci


@FactorRegistry.register("cci_10", aliases=["CCI10"])
class CCI10Factor(FactorBase):
    name = "cci_10"
    category = "momentum"
    status = "deprecated"
    description = "10日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=10\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 10)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：震荡行情中反转信号有效，趋势行情中易钝化\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 10)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.cci(10)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("cci_15", aliases=["CCI15"])
class CCI15Factor(FactorBase):
    name = "cci_15"
    category = "momentum"
    status = "deprecated"
    description = "15日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=15\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 15)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：震荡行情中反转信号有效，趋势行情中易钝化\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 15)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.cci(15)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("cci_20", aliases=["CCI20"])
class CCI20Factor(FactorBase):
    name = "cci_20"
    category = "momentum"
    status = "deprecated"
    description = "20日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=20\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 20)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：震荡行情中反转信号有效，趋势行情中易钝化\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 20)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.cci(20)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("cci_88", aliases=["CCI88"])
class CCI88Factor(FactorBase):
    name = "cci_88"
    category = "momentum"
    status = "deprecated"
    description = "88日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=88\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 88)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：长周期CCI，适合判断大级别超买超卖，信号较少但可靠性高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 88)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.cci(88)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# CR20 指标
# =============================================================================


@FactorRegistry.register("cr_20", aliases=["CR20"])
class CR20Factor(FactorBase):
    name = "cr_20"
    category = "momentum"
    description = "CR指标，N=20"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low）\n"
        "构造/计算方法：\n"
        "1. 中间价 MID = (High + Close_{t-1}) / 2（shift(1)获取昨日收盘）\n"
        "2. 上涨值 = max(High - MID, 0)\n"
        "3. 下跌值 = max(MID - Low, 0)\n"
        "4. CR(N=20) = Σ(上涨值) / Σ(下跌值) × 100\n"
        "注：本实现使用 (high + low).shift(1) / 2 计算中间价\n"
        "经济含义：中间意愿指标，反映多空双方主动性能量对比\n"
        "符号处理/解读：CR>100表示多头能量占优，CR<100表示空头能量占优\n"
        "缺失处理：下跌和为0时返回100，数据不足时返回空 float Series\n"
        "使用场景/局限：常与AR、BR指标配合使用，单一使用时可靠性较低\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        n = 20
        prev_mid = (df["high"] + df["low"]).shift(1) / 2
        rise = (df["high"] - prev_mid).clip(lower=0)
        fall = (prev_mid - df["low"]).clip(lower=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fall_sum = fall.rolling(window=n).sum()
            result = np.where(
                fall_sum == 0, 100, rise.rolling(window=n).sum() / fall_sum * 100
            )
        result = pd.Series(result, index=df.index)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import rolling_sum as _rsum
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        n = 20
        hl = ctx.high + ctx.low
        prev_mid = _rshift(hl, ctx.gl, 1).to_numpy(dtype=float) / 2
        rise = np.clip(ctx.high - prev_mid, 0, None)
        fall = np.clip(prev_mid - ctx.low, 0, None)
        rise_sum = _rsum(rise, ctx.gl, n, 1).to_numpy(dtype=float)
        fall_sum = _rsum(fall, ctx.gl, n, 1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(fall_sum == 0, 100.0, rise_sum / fall_sum * 100.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# BBI动量
# =============================================================================


@FactorRegistry.register("bbic", aliases=["BBIC"])
class BBICFactor(FactorBase):
    name = "bbic"
    category = "momentum"
    status = "deprecated"
    description = "BBI动量"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA3 = SMA(Close, 3)\n"
        "2. MA6 = SMA(Close, 6)\n"
        "3. MA12 = SMA(Close, 12)\n"
        "4. MA24 = SMA(Close, 24)\n"
        "5. BBI = (MA3 + MA6 + MA12 + MA24) / 4\n"
        "6. BBIC = BBI / Close\n"
        "7. 截断至 [-20, 20]\n"
        "经济含义：多空指标，衡量价格相对于多周期均线综合水平的位置\n"
        "符号处理/解读：正值表示价格在BBI之上偏多，负值表示偏空；绝对值越大偏离越远\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：综合多周期均线信息，趋势行情中效果较好，震荡中信号频繁\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma3 = df["close"].rolling(window=3).mean()
        ma6 = df["close"].rolling(window=6).mean()
        ma12 = df["close"].rolling(window=12).mean()
        ma24 = df["close"].rolling(window=24).mean()
        bbi = (ma3 + ma6 + ma12 + ma24) / 4
        result = safe_divide(bbi, df["close"]).clip(lower=-20, upper=20)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        bbi = (ctx.ma(3) + ctx.ma(6) + ctx.ma(12) + ctx.ma(24)) / 4.0
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ctx.close != 0, bbi / ctx.close, np.nan)
            result = np.clip(result, -20.0, 20.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# 力道指标
# =============================================================================


@FactorRegistry.register("bear_power", aliases=["BEAR_POWER"])
class BearPowerFactor(FactorBase):
    name = "bear_power"
    category = "momentum"
    status = "deprecated"
    description = "空头力道"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（low、close）\n"
        "构造/计算方法：\n"
        "1. EMA13 = EMA(Close, span=13)\n"
        "2. BearPower = (Low - EMA13) / Close × 100\n"
        "注：本实现使用 (df['low'] - ema13) / df['close']\n"
        "经济含义：衡量空头打压力量，最低价显著低于EMA13表示空头占优\n"
        "符号处理/解读：负值且绝对值越大表示空头力量越强\n"
        "缺失处理：数据不足或分母为零时返回空 float Series\n"
        "使用场景/局限：作为多空力量对比的子信号，需与多头力道配合使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = _safe_ema(df["close"], 13)
        result = (df["low"] - ema13) / df["close"].replace(0, np.nan)
        result = result.replace([np.inf, -np.inf], np.nan)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ema13 = ctx.ema(13)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ctx.close != 0, (ctx.low - ema13) / ctx.close, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("bull_power", aliases=["BULL_POWER"])
class BullPowerFactor(FactorBase):
    name = "bull_power"
    category = "momentum"
    status = "deprecated"
    description = "多头力道"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、close）\n"
        "构造/计算方法：\n"
        "1. EMA13 = EMA(Close, span=13)\n"
        "2. BullPower = (High - EMA13) / Close × 100\n"
        "注：本实现使用 (df['high'] - ema13) / df['close']\n"
        "经济含义：衡量多头拉升力量，最高价显著高于EMA13表示多头占优\n"
        "符号处理/解读：正值越大表示多头力量越强\n"
        "缺失处理：数据不足或分母为零时返回空 float Series\n"
        "使用场景/局限：作为多空力量对比的子信号，需与空头力道配合使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = _safe_ema(df["close"], 13)
        result = (df["high"] - ema13) / df["close"].replace(0, np.nan)
        result = result.replace([np.inf, -np.inf], np.nan)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ema13 = ctx.ema(13)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ctx.close != 0, (ctx.high - ema13) / ctx.close, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# 价格位置因子
# =============================================================================


@FactorRegistry.register(
    "fifty_two_week_close_rank", aliases=["FIFTY_TWO_WEEK_CLOSE_RANK"]
)
class FiftyTwoWeekCloseRankFactor(FactorBase):
    name = "fifty_two_week_close_rank"
    category = "momentum"
    description = "当前价格在过去1年中的位置（百分位排名）"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 滚动窗口 N = 250 日\n"
        "2. 对每个位置 current，计算窗口内历史价格 ≥ current 的比例\n"
        "3. PercentileRank = Σ(past ≥ current) / (N-1) × 100\n"
        "注：本实现使用 rolling(250).apply(_percentile_rank)，其中 past = x[:-1]\n"
        "经济含义：当前价格在过去52周历史区间中的百分位排名\n"
        "符号处理/解读：值越高表示价格处于历史相对高位，动量偏强\n"
        "缺失处理：窗口内数据不足时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：经典动量因子，趋势延续行情中效果突出\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取250天数据用于warmup
        fetch_count = max(count + 250, 500) if count else 500
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile_rank(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            past = x[:-1]
            return (past <= current).sum() / len(past) * 100

        result = df["close"].rolling(window=250).apply(_percentile_rank, raw=True)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import rolling_rank as _rrank

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        # rolling_rank returns percentile (0-1), scale to 0-100
        result = _rrank(ctx.close, ctx.gl, 250, 1).to_numpy(dtype=float) * 100.0
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("price_1m", aliases=["PRICE_1M"])
class Price1mFactor(FactorBase):
    name = "price_1m"
    category = "momentum"
    description = "收盘价相对于过去1个月均值的偏离程度"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA21 = SMA(Close, 21)\n"
        "2. Price1m = Close / MA21 - 1\n"
        "注：21日约等于1个月交易日\n"
        "经济含义：衡量价格相对近1月均线的偏离比例，反映短期超买超卖\n"
        "符号处理/解读：正值表示价格在均线上方偏强，负值表示偏弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：短期动量因子，适合捕捉趋势加速和均值回归机会\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        ma_21 = df["close"].rolling(window=21).mean()
        result = safe_divide(df["close"], ma_21) - 1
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ma_21 = ctx.ma(21)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ma_21 != 0, ctx.close / ma_21 - 1.0, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("price_3m", aliases=["PRICE_3M"])
class Price3mFactor(FactorBase):
    name = "price_3m"
    category = "momentum"
    description = "收盘价相对于过去3个月均值的偏离程度"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA61 = SMA(Close, 61)\n"
        "2. Price3m = Close / MA61 - 1\n"
        "注：61日约等于3个月交易日\n"
        "经济含义：衡量价格相对近3月均线的偏离比例，反映中期超买超卖\n"
        "符号处理/解读：正值表示价格在均线上方偏强，负值表示偏弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：中期动量因子，适合跟踪中期趋势走势\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        ma_61 = df["close"].rolling(window=61).mean()
        result = safe_divide(df["close"], ma_61) - 1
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ma_61 = ctx.ma(61)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ma_61 != 0, ctx.close / ma_61 - 1.0, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("price_1y", aliases=["PRICE_1Y"])
class Price1yFactor(FactorBase):
    name = "price_1y"
    category = "momentum"
    description = "收盘价相对于过去1年均值的偏离程度"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA250 = SMA(Close, 250)\n"
        "2. Price1y = Close / MA250 - 1\n"
        "注：250日约等于1年交易日\n"
        "经济含义：衡量价格相对近1年均线的偏离比例，反映长期超买超卖\n"
        "符号处理/解读：正值表示价格在年线上方偏强，负值表示偏弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：长期动量因子，适合判断大级别趋势方向\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取250天数据用于warmup
        fetch_count = max(count + 250, 500) if count else 500
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        ma_250 = df["close"].rolling(window=250).mean()
        result = safe_divide(df["close"], ma_250) - 1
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ma_250 = ctx.ma(250)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ma_250 != 0, ctx.close / ma_250 - 1.0, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("plrc_6", aliases=["PLRC6"])
class Plrc6Factor(FactorBase):
    name = "plrc_6"
    category = "momentum"
    description = "6日收盘价格与日期线性回归系数"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 对窗口内收盘价归一化：y = Close / mean(Close)\n"
        "2. 时间序列：t = [0, 1, 2, ..., n-1]，n=6\n"
        "3. 线性回归：y = α + β × t\n"
        "4. 返回斜率系数 β = Σ((tᵢ - mean(t))(yᵢ - mean(y))) / Σ((tᵢ - mean(t))²)\n"
        "注：本实现使用 np.polyfit(t, y, 1) 返回 [β, α]，取 coeffs[0]\n"
        "经济含义：衡量短期价格趋势的方向和斜率强度\n"
        "符号处理/解读：正值为上升趋势，负值为下降趋势；绝对值越大趋势越陡\n"
        "缺失处理：数据不足或均值接近零时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：对价格波动敏感，适合短线趋势判断\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            mean_x = np.mean(x)
            if np.abs(mean_x) < 1e-10:
                return np.nan
            y = x / mean_x
            t = np.arange(len(y))
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]

        result = df["close"].rolling(window=6).apply(_slope, raw=True)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.plrc(6)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("plrc_12", aliases=["PLRC12"])
class Plrc12Factor(FactorBase):
    name = "plrc_12"
    category = "momentum"
    description = "12日收盘价格与日期线性回归系数"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 对窗口内收盘价归一化：y = Close / mean(Close)\n"
        "2. 时间序列：t = [0, 1, 2, ..., n-1]，n=12\n"
        "3. 线性回归：y = α + β × t\n"
        "4. 返回斜率系数 β = Σ((tᵢ - mean(t))(yᵢ - mean(y))) / Σ((tᵢ - mean(t))²)\n"
        "注：本实现使用 np.polyfit(t, y, 1) 返回 [β, α]，取 coeffs[0]\n"
        "经济含义：衡量中期价格趋势的方向和斜率强度\n"
        "符号处理/解读：正值为上升趋势，负值为下降趋势；绝对值越大趋势越陡\n"
        "缺失处理：数据不足或均值接近零时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：比短期斜率更平滑，适合中期趋势跟踪\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            mean_x = np.mean(x)
            if np.abs(mean_x) < 1e-10:
                return np.nan
            y = x / mean_x
            t = np.arange(len(y))
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]

        result = df["close"].rolling(window=12).apply(_slope, raw=True)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.plrc(12)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("plrc_24", aliases=["PLRC24"])
class Plrc24Factor(FactorBase):
    name = "plrc_24"
    category = "momentum"
    description = "24日收盘价格与日期线性回归系数"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 对窗口内收盘价归一化：y = Close / mean(Close)\n"
        "2. 时间序列：t = [0, 1, 2, ..., n-1]，n=24\n"
        "3. 线性回归：y = α + β × t\n"
        "4. 返回斜率系数 β = Σ((tᵢ - mean(t))(yᵢ - mean(y))) / Σ((tᵢ - mean(t))²)\n"
        "注：本实现使用 np.polyfit(t, y, 1) 返回 [β, α]，取 coeffs[0]\n"
        "经济含义：衡量中长期价格趋势的方向和斜率强度\n"
        "符号处理/解读：正值为上升趋势，负值为下降趋势；绝对值越大趋势越陡\n"
        "缺失处理：数据不足或均值接近零时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：趋势稳定性高但滞后性大，适合中长期持有决策\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            mean_x = np.mean(x)
            if np.abs(mean_x) < 1e-10:
                return np.nan
            y = x / mean_x
            t = np.arange(len(y))
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]

        result = df["close"].rolling(window=24).apply(_slope, raw=True)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.plrc(24)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# 价量趋势 VPT
# =============================================================================


@FactorRegistry.register("single_day_vpt", aliases=["VPT"])
class SingleDayVPTFactor(FactorBase):
    name = "single_day_vpt"
    category = "momentum"
    description = "单日价量趋势"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. VPT = Return_t × Volume_t\n"
        "注：本实现使用 df['close'].pct_change() * df['volume']\n"
        "经济含义：价量趋势指标，价格上涨伴随放量则正值较大，反映动量强度\n"
        "符号处理/解读：正值表示上涨有量能支撑，负值表示下跌有量能确认\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：单日波动大，通常需平滑处理后再做判断\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = df["close"].pct_change(fill_method=None) * df["volume"]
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import pct_change as _rpct

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        result = ret * ctx.volume
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("single_day_vpt_6", aliases=["VPT6"])
class SingleDayVPT6Factor(FactorBase):
    name = "single_day_vpt_6"
    category = "momentum"
    description = "单日价量趋势6日均值"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 单日VPT = Return_t × Volume_t\n"
        "3. VPT_6 = SMA(VPT, 6)\n"
        "注：本实现使用 pct_change() * volume 后 rolling(6).mean()\n"
        "经济含义：平滑后的价量趋势，反映短期量价动量方向\n"
        "符号处理/解读：正值表示近期量价配合上涨，负值表示配合下跌\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：较单日VPT信号更稳定，适合短线动量跟踪\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vpt = df["close"].pct_change(fill_method=None) * df["volume"]
        result = vpt.rolling(window=6).mean()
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import pct_change as _rpct
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        vpt = ret * ctx.volume
        result = _rm(vpt, ctx.gl, 6, 1).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("single_day_vpt_12", aliases=["VPT12"])
class SingleDayVPT12Factor(FactorBase):
    name = "single_day_vpt_12"
    category = "momentum"
    description = "单日价量趋势12均值"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 单日VPT = Return_t × Volume_t\n"
        "3. VPT_12 = SMA(VPT, 12)\n"
        "注：本实现使用 pct_change() * volume 后 rolling(12).mean()\n"
        "经济含义：平滑后的价量趋势，反映中期量价动量方向\n"
        "符号处理/解读：正值表示近期量价配合上涨，负值表示配合下跌\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：较6日VPT更平滑，适合中期趋势确认\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vpt = df["close"].pct_change(fill_method=None) * df["volume"]
        result = vpt.rolling(window=12).mean()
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import pct_change as _rpct
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        vpt = ret * ctx.volume
        result = _rm(vpt, ctx.gl, 12, 1).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# 量价因子 Volume1M
# =============================================================================


@FactorRegistry.register("volume_1m", aliases=["VOLUME_1M"])
class Volume1MFactor(FactorBase):
    name = "volume_1m"
    category = "momentum"
    description = "当前交易量相比过去1个月日均交易量与过去20日日均收益率乘积"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 均量 Vol_MA = SMA(Volume, 20)\n"
        "3. 均收益 Ret_MA = SMA(Return, 20)\n"
        "4. Volume1M = (Volume / Vol_MA) × Ret_MA\n"
        "注：本实现使用 volume.rolling(20).mean() 和 pct_change().rolling(20).mean()\n"
        "经济含义：结合相对成交量与平均收益的乘积，衡量量价驱动的动量\n"
        "符号处理/解读：正值表示放量上涨动量强，负值表示放量下跌动量弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：同时捕捉成交量和价格信息，适合识别趋势启动信号\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vol_ma = df["volume"].rolling(window=20).mean()
        ret_ma = df["close"].pct_change(fill_method=None).rolling(window=20).mean()
        result = safe_divide(df["volume"], vol_ma) * ret_ma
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import pct_change as _rpct
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        vol_ma20 = _rm(ctx.volume, ctx.gl, 20, 1).to_numpy(dtype=float)
        ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        ret_ma = _rm(ret, ctx.gl, 20, 1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(vol_ma20 != 0, ctx.volume / vol_ma20 * ret_ma, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =============================================================================
# TRIX 终极指标
# =============================================================================


@FactorRegistry.register("trix_5", aliases=["TRIX5"])
class TRIX5Factor(FactorBase):
    name = "trix_5"
    category = "momentum"
    status = "deprecated"
    description = "5日终极指标TRIX"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. TR1 = EMA(Close, span=5)\n"
        "2. TR2 = EMA(TR1, span=5)\n"
        "3. TR3 = EMA(TR2, span=5)\n"
        "4. TRIX(5) = (TR3_t - TR3_{t-1}) / TR3_{t-1} × 100\n"
        "注：本实现使用 ewm(span=5) 三次平滑，分子为 tr3 - tr3.shift(1)\n"
        "经济含义：三重指数平滑消除短期噪声，衡量趋势加速度\n"
        "符号处理/解读：正值表示趋势加速向上，负值表示趋势加速向下\n"
        "缺失处理：分母接近零时返回NaN，数据不足返回空 float Series\n"
        "使用场景/局限：信号滞后但方向判断准确，适合趋势跟踪策略\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = df["close"].ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        tr3_shift = tr3.shift(1)
        result = np.where(
            np.abs(tr3_shift) < 1e-10,
            np.nan,
            (tr3 - tr3_shift) / tr3_shift * 100,
        )
        result = pd.Series(result, index=df.index)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.trix(5)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("trix_10", aliases=["TRIX10"])
class TRIX10Factor(FactorBase):
    name = "trix_10"
    category = "momentum"
    status = "deprecated"
    description = "10日终极指标TRIX"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. TR1 = EMA(Close, span=10)\n"
        "2. TR2 = EMA(TR1, span=10)\n"
        "3. TR3 = EMA(TR2, span=10)\n"
        "4. TRIX(10) = (TR3_t - TR3_{t-1}) / TR3_{t-1} × 100\n"
        "注：本实现使用 ewm(span=10) 三次平滑，分子为 tr3 - tr3.shift(1)\n"
        "经济含义：三重指数平滑消除短期噪声，衡量趋势加速度\n"
        "符号处理/解读：正值表示趋势加速向上，负值表示趋势加速向下\n"
        "缺失处理：分母接近零时返回NaN，数据不足返回空 float Series\n"
        "使用场景/局限：信号滞后但方向确定准确，适合趋势跟踪策略\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = df["close"].ewm(span=10, adjust=False).mean()
        tr2 = tr1.ewm(span=10, adjust=False).mean()
        tr3 = tr2.ewm(span=10, adjust=False).mean()
        tr3_shift = tr3.shift(1)
        result = np.where(
            np.abs(tr3_shift) < 1e-10,
            np.nan,
            (tr3 - tr3_shift) / tr3_shift * 100,
        )
        result = pd.Series(result, index=df.index)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date, self.data_source, 0, **kwargs
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        result = ctx.trix(10)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "reversal_1y", aliases=["REVERSAL_1Y", "long_term_reversal_1y"]
)
class Reversal3YFactor(FactorBase):
    name = "reversal_1y"
    category = "momentum"
    description = "1年长期反转因子"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. Ret_1Y = Close / Close.shift(250) - 1\n"
        "注：250个交易日约等于1年\n"
        "经济含义：衡量过去1年的累计收益，反映长期趋势反转效应（De Bondt & Thaler, 1985）\n"
        "符号处理/解读：正值表示过去1年上涨，负值表示过去1年下跌\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：长期反转因子，过去1年涨幅大的股票未来可能表现不佳\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 250, 1000) if count else 1000
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = safe_divide(df["close"], df["close"].shift(250)) - 1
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        opts = dict(kwargs)
        opts.setdefault("count", 2000)
        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, None, self.data_source, 250, **opts
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ng = int(ctx.gl.max()) + 1 if len(ctx.gl) > 0 else 0
        shifted = group_shift_n(ctx.close, ctx.gl, ng, 250)
        result = safe_divide(ctx.close, shifted) - 1
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "reversal_2y", aliases=["REVERSAL_2Y", "long_term_reversal_2y"]
)
class Reversal5YFactor(FactorBase):
    name = "reversal_2y"
    category = "momentum"
    description = "2年长期反转因子"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. Ret_2Y = Close / Close.shift(400) - 1\n"
        "注：400个交易日约等于1.6年（数据源限制580天）\n"
        "经济含义：衡量过去约1.6年的累计收益，反映中期反转效应\n"
        "符号处理/解读：正值表示过去上涨，负值表示过去下跌\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：中期反转因子，适合判断中等周期顶底\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 400, 1000) if count else 1000
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = safe_divide(df["close"], df["close"].shift(400)) - 1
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
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


__all__ = [
    "AroonDown25Factor",
    "AroonUp25Factor",
    "BBICFactor",
    "BearPowerFactor",
    "BullPowerFactor",
    "MASSFactor",
    "Rank1mFactor",
    "Reversal3YFactor",
    "Reversal5YFactor",
    "TRIX5Factor",
    "TRIX10Factor",
]


@FactorRegistry.register(
    "vroc12_price_rev", aliases=["VROC12_PRICE_REV", "vroc12_price_reversal"]
)
class VROC12PriceRevFactor(FactorBase):
    name = "vroc12_price_rev"
    category = "momentum"
    description = "12日价格ROC反转 + 5日动量过滤（QuantGPT v19）"
    detail = (
        "数据来源：日线行情 close（qfq 前复权收盘价）\n"
        "构造/计算方法：\n"
        "1. roc_12d = (close[-1] / close[-13]) - 1.0\n"
        "2. mom_5d  = (close[-1] / close[-6]) - 1.0\n"
        "3. 若 mom_5d > -0.15：score = -roc_12d（跌得多得分高，反转买入）\n"
        "4. 若 mom_5d <= -0.15：NaN（过滤掉持续暴跌，避免接飞刀）\n"
        "注：每个交易日滚动计算；mom_5d <= -0.15 的日期为 NaN，\n"
        "排名归一化 step 自动跳过 NaN。\n"
        "经济含义：双窗口确认的反转策略——12日跌得多 + 5日不深跌，\n"
        "避免在下跌趋势中抄底。\n"
        "符号处理/解读：正值表示反转潜力大；NaN 表示动量过滤条件不满足\n"
        "缺失处理：数据不足 18 日返回空 Series；NaN 由下游 rank 跳过\n"
        "使用场景/局限：适用于动量反转选股，在横盘和弱趋势中有效；\n"
        "mom_5d 阈值 -0.15 为经验参数，极端行情可能全部 NaN\n"
    )
    min_history = 18

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        require_columns(df, "close")
        close = df["close"].values.astype(float)
        n = len(close)
        if n < 18:
            return pd.Series(dtype=float)

        result = pd.Series(np.nan, index=df.index, dtype=float)
        for t in range(17, n):
            p_curr = close[t]
            p_12d_ago = close[t - 12]
            if p_12d_ago <= 0:
                continue
            roc_12d = (p_curr / p_12d_ago) - 1.0

            p_5d_ago = close[t - 5]
            mom_5d = (p_curr / p_5d_ago) - 1.0 if p_5d_ago > 0 else 0.0

            if mom_5d > -0.15:
                result.iloc[t] = -roc_12d

        if count:
            result = _trim_result(result, count)
        return _trim_result(result, count)


@FactorRegistry.register(
    "reversal_5y",
    aliases=["REVERSAL_5Y", "long_term_reversal_5y", "long_term_reversal"],
)
class Reversal5YTrueFactor(FactorBase):
    """5 年长期反转因子（真 5y，n=504 交易日）。

    与 reversal_2y（shift 400，约 1.6y）不同，本因子使用 504 个交易日 ≈ 5 年，
    对应 quant_lab/momentum.py::long_term_reversal(close, n=504) 的默认实现。
    经典学术长期反转（De Bondt & Thaler, 1985）用的是 3-5 年窗口。
    """

    name = "reversal_5y"
    category = "momentum"
    description = "5 年长期反转因子 (n=504 交易日)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日 K 线 (close)\n"
        "构造/计算方法：\n"
        "1. Ret_5Y = -Close.pct_change(504)\n"
        "2. 取相反号，使得过去 5 年涨幅大的股票因子值小（更可能反转下跌）\n"
        "注：504 个交易日 ≈ 5 年（A 股每年约 244 个交易日）\n"
        "经济含义：De Bondt & Thaler (1985) 长期反转效应，过去 3-5 年赢家未来 1-3 年\n"
        "             倾向跑输 past losers；与短期反转 (1M) 和中期动量 (12M) 不同周期长度\n"
        "符号处理/解读：正值表示过去 5 年下跌，负值表示过去 5 年上涨\n"
        "缺失处理：数据不足 504+ 个交易日返回空 float Series\n"
        "使用场景/局限：长期反转噪音大、回撤周期长，需配合估值/质量因子使用\n"
    )
    min_history = 504

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 504, 1000) if count else 1000
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        require_columns(df, "close")
        result = -df["close"].pct_change(504, fill_method=None)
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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        opts = dict(kwargs)
        opts.setdefault("count", 2000)
        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, None, self.data_source, 504, **opts
        )
        if ctx.daily.empty:
            return pd.DataFrame()
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ng = int(ctx.gl.max()) + 1 if len(ctx.gl) > 0 else 0
        shifted = group_shift_n(ctx.close, ctx.gl, ng, 504)
        result = -(safe_divide(ctx.close, shifted) - 1.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
