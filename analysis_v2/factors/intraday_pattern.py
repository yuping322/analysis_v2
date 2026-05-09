"""
日内模式/周期性因子

包括开盘收益率（OpeningReturn）、收盘收益率（ClosingReturn）、
日内反转（IntradayReversal）和午间收益（MiddayReturn）等因子。
基于 5 分钟分时数据计算。
"""
from __future__ import annotations


from typing import Optional
import logging
import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric

logger = logging.getLogger(__name__)


@FactorRegistry.register("opening_return", aliases=["open_ret", "开盘收益率"])
class OpeningReturnFactor(FactorBase):
    """开盘收益率因子：衡量开盘价相对于前一日收盘价的变化。

    Opening Return = (first_bar_open - prev_close) / prev_close
    """

    name = "opening_return"
    category = "intraday"
    description = "开盘收益率，(首根K线开盘价 - 前一日收盘价) / 前一日收盘价"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用首根 K 线 open 价格与前一交易日的 close 价格（来自 get_stock_daily）。\n"
        "构造/计算方法：\n"
        "1. OpenReturn = (Open(first_bar) - Close(prev_day)) / Close(prev_day)\n"
        "2. 首根 K 线开盘价取自当日第一条记录\n"
        "3. 前收盘价优先从当日数据中的 prev_close 字段获取，"
        "否则通过 get_stock_daily 接口获取前一交易日收盘价\n"
        "注：反映隔夜期间信息积累对开盘价格的影响。\n"
        "经济含义：度量隔夜信息对开盘价格的影响程度。"
        "大幅高开或低开通常反映了隔夜新闻或外盘变化。\n"
        "符号处理/解读：正值表示高开（隔夜利好），"
        "负值表示低开（隔夜利空），绝对值越大表示隔夜冲击越强。\n"
        "缺失处理：数据为空、缺少 open/prev_close、前收盘接近零或获取失败时返回空 Series。\n"
        "使用场景/局限：常用于事件驱动分析与隔夜效应研究。"
        "对前收盘数据质量敏感，需处理停牌等特殊情况。"
    )

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])

        if "prev_close" in df.columns:
            prev_close = float(df["prev_close"].iloc[0])
        else:
            prev_close = self._get_prev_close(symbol, date_str)

        if abs(prev_close) < 1e-12 or np.isnan(prev_close):
            return pd.Series(dtype=float)

        opening_ret = (first_open - prev_close) / prev_close
        return pd.Series([opening_ret], index=[pd.Timestamp(date_str)])

    def _get_prev_close(self, symbol: str, date_str: str) -> float:
        try:
            prev_date = pd.Timestamp(date_str) - pd.DateOffset(days=1)
            while prev_date.dayofweek >= 5:
                prev_date = prev_date - pd.DateOffset(days=1)
            prev_df = self.data_source.get_stock_daily(
                symbol, end_date=prev_date.strftime("%Y-%m-%d"), count=1, adjust="qfq"
            )
            if not prev_df.empty:
                return float(prev_df["close"].iloc[-1])
        except Exception as e:
            logger.warning(f"get_prev_close failed for {symbol}: {e}")
        return np.nan


@FactorRegistry.register("closing_return", aliases=["close_ret", "收盘收益率"])
class ClosingReturnFactor(FactorBase):
    """收盘收益率因子：衡量收盘价相对于开盘价的变化。

    Closing Return = (last_bar_close - first_bar_open) / first_bar_open
    """

    name = "closing_return"
    category = "intraday"
    description = "收盘收益率，(最后一根K线收盘价 - 首根K线开盘价) / 首根K线开盘价"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用首根 K 线 open 与最后一根 K 线的 close 价格。\n"
        "构造/计算方法：\n"
        "1. ClosingReturn = (Close(last_bar) - Open(first_bar)) / Open(first_bar)\n"
        "2. Open(first_bar) = 当日首根5分钟K线开盘价\n"
        "3. Close(last_bar) = 当日末根5分钟K线收盘价\n"
        "注：衡量开盘到收盘的整体收益率，是最直观的日内收益指标。\n"
        "经济含义：度量当日开盘至收盘的整体价格变化方向与幅度，"
        "反映当日日内行情的总体趋势。\n"
        "符号处理/解读：正值表示日内整体上涨，负值表示整体下跌，"
        "零值表示收盘价与开盘价持平。\n"
        "缺失处理：数据为空、缺少 open 或 close 列、首根开盘价接近零时返回空 Series。\n"
        "使用场景/局限：作为最直观的日内收益率指标，"
        "常与开盘收益率联合使用以分离隔夜效应与日内效应。"
        "仅反映价格变化总量，不包含日内路径信息。"
    )

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])
        last_close = float(df["close"].iloc[-1])

        if abs(first_open) < 1e-12:
            return pd.Series(dtype=float)

        closing_ret = (last_close - first_open) / first_open
        return pd.Series([closing_ret], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_reversal", aliases=["intraday_rev", "日内反转"])
class IntradayReversalFactor(FactorBase):
    """日内反转因子：衡量价格从日内中位价的回归程度。

    Intraday Reversal = (close - median_intraday_price) / median_intraday_price
    正值表示价格高于日内中位，负值表示价格低于日内中位。
    """

    name = "intraday_reversal"
    category = "intraday"
    description = "日内反转指标，(收盘价 - 日内中位价) / 日内中位价"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用当日所有 K 线的 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. median_close = median(Close₁, Close₂, ..., Closeₘ)，取所有收盘价的中位数\n"
        "2. IntradayReversal = (Close(last_bar) - median_close) / median_close\n"
        "注：中位数计算对极端值稳健，能更好地反映日内价格中枢。\n"
        "经济含义：度量收盘价相对于日内价格中枢的偏离程度，"
        "反映价格在日内是否出现均值回复特征。\n"
        "符号处理/解读：正值表示收盘价高于日内中位价（尾盘走强），"
        "负值表示收盘价低于日内中位价（尾盘走弱），"
        "绝对值大小表示偏离程度。\n"
        "缺失处理：数据为空、缺少 close 列或中位价接近零时返回空 Series。\n"
        "使用场景/局限：作为简单的日内反转/趋势指标，"
        "可用于识别尾盘动量效应。中位数比均值对极端值更稳健。"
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
        df = df.sort_index()
        last_close = float(df["close"].iloc[-1])

        median_price = float(df["close"].median())
        if abs(median_price) < 1e-12:
            return pd.Series(dtype=float)

        reversal = (last_close - median_price) / median_price
        return pd.Series([reversal], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("midday_return", aliases=["midday_ret", "午间收益"])
class MiddayReturnFactor(FactorBase):
    """午间收益因子：衡量中国股市午休前后（11:30 至 13:00）的价格变化。

    计算 11:30 收盘价到 13:00 后第一根K线开盘价之间的收益率。
    反映午休效应（lunch break effect）。
    """

    name = "midday_return"
    category = "intraday"
    description = "午间收益率，衡量11:30至13:00午休前后的价格变化"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "将数据按时间分为午前（≤ 11:30）和午后（≥ 13:00）两个时段。\n"
        "构造/计算方法：\n"
        "1. last_morning_close = Close(11:30最后一根K线)\n"
        "2. first_afternoon_open = Open(13:00后第一根K线)\n"
        "3. MiddayReturn = (first_afternoon_open - last_morning_close) / last_morning_close\n"
        "注：反映午休期间隔（1.5小时）信息积累对价格的冲击。\n"
        "经济含义：捕捉中国股市特有的午休效应（lunch break effect），"
        "度量午休期间信息积累对开盘价的冲击。\n"
        "符号处理/解读：正值表示午后高开（午间利好），"
        "负值表示午后低开（午间利空），绝对值表示冲击力度。\n"
        "缺失处理：数据为空、缺少 close 列、午前或午后无数据、"
        "午前收盘价接近零时返回空 Series。\n"
        "使用场景/局限：仅适用于存在午休机制的中国 A 股市场。"
        "对分时数据的时段划分精度敏感，需确保时间索引格式一致。"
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
        df = df.sort_index()

        morning_cutoff = pd.Timestamp(date_str).replace(hour=11, minute=30, second=0)
        afternoon_start = pd.Timestamp(date_str).replace(hour=13, minute=0, second=0)

        morning_bars = df[df.index <= morning_cutoff]
        afternoon_bars = df[df.index >= afternoon_start]

        if morning_bars.empty or afternoon_bars.empty:
            return pd.Series(dtype=float)

        last_morning_close = float(morning_bars["close"].iloc[-1])
        first_afternoon_open = float(afternoon_bars["open"].iloc[0])

        if abs(last_morning_close) < 1e-12:
            return pd.Series(dtype=float)

        midday_ret = (first_afternoon_open - last_morning_close) / last_morning_close
        return pd.Series([midday_ret], index=[pd.Timestamp(date_str)])
