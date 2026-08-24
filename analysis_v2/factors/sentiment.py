"""
市场情绪因子模块

包含以下因子：
    - AR / BR / ARBR: 人气指标/意愿指标系列
    - average_turnover_20d/60d/120d: 不同周期的平均换手率
    - turnover_volatility: 换手率波动率（20日标准差）
    - PSY: 心理线指标
    - VR: 成交量比率
    - WVAD / MAWVAD: 威廉变异离散量及其均线
    - VDIFF / VDEA / VMACD: 成交量MACD指标系列

用法：
    from analysis_v2.factors import compute_factor
    ar = compute_factor("ar", "000001.XSHE")
    vmacd = compute_factor("vmacd", "000001.XSHE")
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

# VDIFF/VDEA/VMACD 用的是不衰减到 0 的 EMA(26)，跟固定窗口滚动指标不同：
# 差几十天warmup不会让它从"错"变"对"，只会让残差比例慢慢缩小，要给到
# 足够深的历史两边残差才会小到落在测试容差以内——见
# test_equivalence_sentiment.py::vdiff/vdea/vmacd 的回归排查。
_EMA_WARMUP_TRADING_DAYS = 900


@FactorRegistry.register("ar", aliases=["AR", "ar_indicator"])
class ARFactor(FactorBase):
    name = "ar"
    category = "sentiment"
    description = "人气指标 = N日内(最高价-开市价)之和 / N日内(开市价-最低价)之和 * 100"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. AR = Σ(High - Open) / Σ(Open - Low) × 100（26日）\n2. BR = Σ(High - Close₋₁) / Σ(Close₋₁ - Low) × 100（26日）\n注：AR反映开盘价与最高最低的关系，BR反映昨日收盘与今日高低的关系\n"
        "经济含义：以开盘价为基准衡量多空双方力量对比\n"
        "符号处理/解读：AR>100 多方占优，AR<100 空方占优；AR>150 为超买，AR<60 为超卖\n"
        "缺失处理：行情缺失返回空 Series；通过 count+50 预留 warmup 窗口\n"
        "使用场景/局限：适用于震荡行情，单边趋势中参考价值下降；分母最小0.0001避免除零"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # count 未传时也要留出 26 日滚动窗口的 warmup 边际，否则 compute()
        # 自己取到的 250 行数据里前 25 行必然是 NaN，跟有充足边际的
        # compute_batch() 在窗口起点附近对不上（见
        # test_equivalence_sentiment.py 的回归）。
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250 + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df["high"] - df["open"]
        ol = np.maximum(df["open"] - df["low"], 0.0001)
        result = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        # 丢掉窗口不足产生的开头 NaN——compute_batch() 靠 start_date 之前的
        # 边际吃到了足量历史，不会有这段 NaN，留着这段头部会跟
        # compute_batch() 在窗口起点附近对不上（见
        # test_equivalence_sentiment.py 的回归）。
        first_valid = result.first_valid_index()
        if first_valid is not None:
            result = result.loc[first_valid:]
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
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.ar(26), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("a_arbr", aliases=["ARBR"])
class ARBRFactor(FactorBase):
    name = "a_arbr"
    category = "sentiment"
    description = "ARBR = AR - BR"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. AR = Σ(High - Open) / Σ(Open - Low) × 100（26日）\n2. BR = Σ(High - Close₋₁) / Σ(Close₋₁ - Low) × 100（26日）\n3. ARBR = AR - BR\n注：AR反映开盘价与最高最低的关系，BR反映昨日收盘与今日高低的关系\n"
        "经济含义：AR衡量多方气势(以开盘价为锚)，BR衡量市场主动买入意愿(以昨收为锚)；差值反映情绪偏差\n"
        "符号处理/解读：AR-BR为正表示多方力量强于市场人气延续；为负表示人气不足\n"
        "缺失处理：行情缺失返回空 Series\n"
        "使用场景/局限：AR与BR结合使用可识别情绪背离；计算依赖前收盘价，上市首日数据不可用"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # count 未传时也要留出 26 日滚动窗口的 warmup 边际，见 ARFactor.compute
        # 的说明。
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250 + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df["high"] - df["open"]
        ol = np.maximum(df["open"] - df["low"], 0.0001)
        ar = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        prev_close = df["close"].shift(1)
        hc = np.maximum(df["high"] - prev_close, 0)
        cl = np.maximum(prev_close - df["low"], 0)
        cl_safe = cl.replace(0, 1e-12)
        br = (
            hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        )
        result = ar - br
        # 丢掉窗口不足产生的开头 NaN，见 ARFactor.compute 的说明。
        first_valid = result.first_valid_index()
        if first_valid is not None:
            result = result.loc[first_valid:]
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
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.ar(26) - ctx.br(26)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "average_turnover_120d", aliases=["AVERAGE_TURNOVER_120D", "avg_turnover_120d"]
)
class AverageTurnover120dFactor(FactorBase):
    name = "average_turnover_120d"
    category = "sentiment"
    description = "120日平均换手率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的120日简单移动平均\n"
        "经济含义：衡量个股长期交投活跃程度\n"
        "符号处理/解读：值越大表示长期换手越活跃；无量纲百分比\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：长期平均对短期活跃度变化不敏感；适合作为风格因子或风险因子使用"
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
        result = df["turnover_rate"].rolling(window=120).mean()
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
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = _rm(ctx.turnover_rate, ctx.gl, 120, 120).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "average_turnover_20d", aliases=["AVERAGE_TURNOVER_20D", "avg_turnover_20d"]
)
class AverageTurnover20dFactor(FactorBase):
    name = "average_turnover_20d"
    category = "sentiment"
    description = "20日平均换手率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的20日简单移动平均\n"
        "经济含义：衡量个股短期交投活跃程度\n"
        "符号处理/解读：值越大表示短期换手越活跃；无量纲百分比\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：短期指标对事件驱动型放量敏感，可用于捕捉短期热度变化"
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
        result = df["turnover_rate"].rolling(window=20).mean()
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
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = _rm(ctx.turnover_rate, ctx.gl, 20, 20).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "average_turnover_60d", aliases=["AVERAGE_TURNOVER_60D", "avg_turnover_60d"]
)
class AverageTurnover60dFactor(FactorBase):
    name = "average_turnover_60d"
    category = "sentiment"
    description = "60日平均换手率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的60日简单移动平均\n"
        "经济含义：衡量个股中期交投活跃程度\n"
        "符号处理/解读：值越大表示中期换手越活跃；无量纲百分比\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：介于20日和120日之间，适合中期交易活跃度评估"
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
        result = df["turnover_rate"].rolling(window=60).mean()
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
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = _rm(ctx.turnover_rate, ctx.gl, 60, 60).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("br", aliases=["BR", "br_indicator"])
class BRFactor(FactorBase):
    name = "br"
    category = "sentiment"
    description = (
        "意愿指标 = N日内(最高价-昨日收盘价)之和 / N日内(昨日收盘价-最低价)之和 * 100"
    )
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. BR = Σ(High - Close₋₁) / Σ(Close₋₁ - Low) × 100（26日）\n注：BR反映昨日收盘与今日高低的关系\n"
        "经济含义：以昨日收盘价为基准衡量市场主动买入意愿\n"
        "符号处理/解读：BR>100 买入意愿强，BR<100 买入意愿弱；BR>300 为超买，BR<50 为超卖\n"
        "缺失处理：行情缺失返回空 Series；分母最小值限1e-12避免除零\n"
        "使用场景/局限：与AR配合使用(ARBR)；依赖前收盘价，新股首个交易日不可用"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # count 未传时也要留出 26 日滚动窗口的 warmup 边际，见 ARFactor.compute
        # 的说明。
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250 + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df["close"].shift(1)
        hc = np.maximum(df["high"] - prev_close, 0)
        cl = np.maximum(prev_close - df["low"], 0)
        cl_safe = cl.replace(0, 1e-12)
        result = (
            hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        )
        # 丢掉窗口不足产生的开头 NaN，见 ARFactor.compute 的说明。
        first_valid = result.first_valid_index()
        if first_valid is not None:
            result = result.loc[first_valid:]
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
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.br(26), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("turnover_volatility", aliases=["TURNOVER_VOLATILITY"])
class TurnoverVolatilityFactor(FactorBase):
    name = "turnover_volatility"
    category = "sentiment"
    description = "换手率相对波动率 = 20个交易日个股换手率的标准差"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的20日滚动标准差\n"
        "经济含义：衡量换手率的波动程度，反映交投活跃度的稳定性\n"
        "符号处理/解读：值越大表示换手率波动越大，市场分歧或不确定性增加\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：可用于识别资金进出异常放量/缩量的时期；不反映换手率方向"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # count 未传时也要留出 20 日滚动窗口的 warmup 边际，见 ARFactor.compute
        # 的说明。
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250 + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)
        result = df["turnover_rate"].rolling(window=20).std()
        # 丢掉窗口不足产生的开头 NaN，见 ARFactor.compute 的说明。
        first_valid = result.first_valid_index()
        if first_valid is not None:
            result = result.loc[first_valid:]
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
        from analysis_v2.indicators.kernels.group_rolling import rolling_std as _rstd

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = _rstd(ctx.turnover_rate, ctx.gl, 20, 20).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("psy", aliases=["PSY", "psy_indicator"])
class PSYFactor(FactorBase):
    name = "psy"
    category = "sentiment"
    description = "心理线指标 = 12日内上涨的天数 / 12 * 100"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. 上涨日 = Closeₜ > Closeₜ₋₁\n2. PSY = 上涨日数 / 总日数 × 100（通常26日）\n"
        "经济含义：反映市场投资者的心理倾向，衡量上涨天数占比\n"
        "符号处理/解读：PSY>75 为超买区域，PSY<25 为超卖区域；极端值预示反转\n"
        "缺失处理：行情缺失返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：简单直观的情绪指标，适合与其他技术指标结合使用；周期可调整"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # count 未传时也要留出滚动窗口的 warmup 边际，见 ARFactor.compute 的说明。
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250 + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        up_days = (df["close"] > df["close"].shift(1)).astype(float)
        # 首行没有前一日收盘价，涨跌不可判断，显式置回 NaN，见 VRFactor.compute
        # 的说明。
        up_days.iloc[0] = np.nan
        result = up_days.rolling(window=12).sum() / 12 * 100
        # 丢掉窗口不足产生的开头 NaN，见 ARFactor.compute 的说明。
        first_valid = result.first_valid_index()
        if first_valid is not None:
            result = result.loc[first_valid:]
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
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.psy(12), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("vr", aliases=["VR", "volume_ratio"])
class VRFactor(FactorBase):
    name = "vr"
    category = "sentiment"
    description = "成交量比率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：(26日内上涨日成交量之和+0.5×平盘日成交量之和)/(26日内下跌日成交量之和+0.5×平盘日成交量之和)×100\n"
        "经济含义：以量能变化衡量市场热度，区分上涨放量与下跌放量\n"
        "符号处理/解读：VR>150 市场过热，VR<70 市场低迷；高位宜谨慎，低位可关注\n"
        "缺失处理：行情或成交量缺失返回空 Series；分母为零时返回 NaN\n"
        "使用场景/局限：适合中期趋势判断；平盘日成交量折半处理"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # count 未传时也要留出 26 日滚动窗口的 warmup 边际，见 ARFactor.compute
        # 的说明。
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250 + WARMUP_MARGIN
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df["close"].shift(1)
        avs = (df["close"] > prev_close).astype(float) * df["volume"]
        bvs = (df["close"] < prev_close).astype(float) * df["volume"]
        cvs = (df["close"] == prev_close).astype(float) * df["volume"]
        # 首行没有前一日收盘价，涨跌不可判断——bool 比较 NaN 会被强制转成
        # False（既不是 NaN 也不是"跌"），把它悄悄计成"跌"，让含首行的
        # 滚动窗口算出偏差结果（不会触发 min_periods 缺失判定）；显式置回
        # NaN 让含首行的窗口正确地整体作废，交给下面 first_valid_index()
        # 一并丢弃。
        avs.iloc[0] = np.nan
        bvs.iloc[0] = np.nan
        cvs.iloc[0] = np.nan
        numerator = (
            avs.rolling(window=window).sum() + 0.5 * cvs.rolling(window=window).sum()
        )
        denominator = (
            bvs.rolling(window=window).sum() + 0.5 * cvs.rolling(window=window).sum()
        )
        result = (numerator / denominator.replace(0, np.nan)) * 100
        # 丢掉窗口不足产生的开头 NaN，见 ARFactor.compute 的说明。
        first_valid = result.first_valid_index()
        if first_valid is not None:
            result = result.loc[first_valid:]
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
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.vr(26), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("wvad", aliases=["WVAD"])
class WVADFactor(FactorBase):
    name = "wvad"
    category = "volume"
    description = "威廉变异离散量"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：(收盘价-开盘价)/(最高价-最低价)×成交量，6日滚动求和\n"
        "经济含义：将收盘价在当日区间的位置与成交量结合，衡量资金累积/派发\n"
        "符号处理/解读：正值=资金累积(收盘偏高价)，负值=资金派发(收盘偏低价)\n"
        "缺失处理：行情缺失返回空 Series；最高-最低为零时返回 NaN\n"
        "使用场景/局限：综合价格与成交量的离散指标；需避免极低波动日导致的异常值"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df["high"] - df["low"]
        hl_safe = hl.replace(0, np.nan)
        co_vol = (df["close"] - df["open"]) / hl_safe * df["volume"]
        result = co_vol.rolling(window=window).sum()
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
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        return vec_to_wide(ctx.wvad(6), ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("mawvad", aliases=["MAWVAD"])
class MAWVADFactor(FactorBase):
    name = "mawvad"
    category = "volume"
    description = "因子WVAD的6日均值"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：先计算 WVAD(6日滚动求和)，再对其取6日简单移动平均\n"
        "经济含义：WVAD的平滑版本，消除短期噪音，反映资金累积/派发的中期趋势\n"
        "符号处理/解读：正值=中期资金累积趋势，负值=中期资金派发趋势\n"
        "缺失处理：行情缺失返回空 Series\n"
        "使用场景/局限：双平滑导致信号滞后；适合识别中期资金流向趋势而非短期拐点"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df["high"] - df["low"]
        hl_safe = hl.replace(0, np.nan)
        co_vol = (df["close"] - df["open"]) / hl_safe * df["volume"]
        wvad = co_vol.rolling(window=window).sum()
        result = wvad.rolling(window=6).mean()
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
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        wvad6 = ctx.wvad(6)
        result = _rm(wvad6, ctx.gl, 6, 6).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("vdiff", aliases=["VDIFF"])
class VDIFFFactor(FactorBase):
    name = "vdiff"
    category = "volume"
    min_history = _EMA_WARMUP_TRADING_DAYS
    description = "VMACD中间变量(成交量快慢线差值)"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 volume\n"
        "构造/计算方法：成交量12日EMA - 成交量26日EMA\n"
        "经济含义：VMACD的快慢线差值，反映成交量短期与长期趋势的偏离\n"
        "符号处理/解读：正值=成交量短期趋势高于长期趋势(放量)，负值=缩量\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：VMACD的中间变量，通常与VDEA、VMACD配合使用；不宜单独作为交易信号"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # EMA(26) 不衰减到 0，count 未传时也要给到 _EMA_WARMUP_TRADING_DAYS
        # 这个量级的边际，否则跟 compute_batch()（用 min_history 拿到同等
        # 深度）比起来 EMA 起点不够早、还没收敛。
        fetch_count = (
            max(count + WARMUP_MARGIN, 250) if count else 250 + _EMA_WARMUP_TRADING_DAYS
        )
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df["volume"].ewm(span=12, adjust=False).mean()
        vema26 = df["volume"].ewm(span=26, adjust=False).mean()
        result = vema12 - vema26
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
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_ewm_alpha as _rewm,
        )

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        vema12 = _rewm(ctx.volume, ctx.gl, 2.0 / 13.0, 1).to_numpy(dtype=float)
        vema26 = _rewm(ctx.volume, ctx.gl, 2.0 / 27.0, 1).to_numpy(dtype=float)
        return vec_to_wide(
            vema12 - vema26, ctx, symbols, start_date, self.name, **kwargs
        )


@FactorRegistry.register("vdea", aliases=["VDEA"])
class VDEAFactor(FactorBase):
    name = "vdea"
    category = "volume"
    min_history = _EMA_WARMUP_TRADING_DAYS
    description = "VMACD中间变量(成交量信号线)"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 volume\n"
        "构造/计算方法：VDIFF(成交量12日EMA-26日EMA)的9日EMA\n"
        "经济含义：VDIFF的均线(信号线)，反映成交量差值平滑趋势\n"
        "符号处理/解读：正值维持上升表示成交量扩张趋势持续\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：VMACD的中间变量，用于与VDIFF交叉判断成交量变化趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 见 VDIFFFactor.compute 的说明。
        fetch_count = (
            max(count + WARMUP_MARGIN, 250) if count else 250 + _EMA_WARMUP_TRADING_DAYS
        )
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df["volume"].ewm(span=12, adjust=False).mean()
        vema26 = df["volume"].ewm(span=26, adjust=False).mean()
        vdiff = vema12 - vema26
        result = vdiff.ewm(span=9, adjust=False).mean()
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
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_ewm_alpha as _rewm,
        )

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        vema12 = _rewm(ctx.volume, ctx.gl, 2.0 / 13.0, 1).to_numpy(dtype=float)
        vema26 = _rewm(ctx.volume, ctx.gl, 2.0 / 27.0, 1).to_numpy(dtype=float)
        vdiff = vema12 - vema26
        vdea = _rewm(vdiff, ctx.gl, 2.0 / 10.0, 1).to_numpy(dtype=float)
        return vec_to_wide(vdea, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("vmacd", aliases=["VMACD"])
class VMACDFactor(FactorBase):
    name = "vmacd"
    category = "volume"
    min_history = _EMA_WARMUP_TRADING_DAYS
    description = "成交量指数平滑异同移动平均线(柱状线)"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 volume\n"
        "构造/计算方法：VDIFF - VDEA = (成交量12日EMA-26日EMA) - 差值9日EMA\n"
        "经济含义：成交量MACD柱状线，反映成交量短期趋势相对于长期趋势的偏离程度\n"
        "符号处理/解读：柱状线为正且扩大=放量加速；柱状线为负且缩小=缩量改善\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：与价格MACD结合使用可判断量价配合情况；EMA参数固定(12,26,9)"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 见 VDIFFFactor.compute 的说明。
        fetch_count = (
            max(count + WARMUP_MARGIN, 250) if count else 250 + _EMA_WARMUP_TRADING_DAYS
        )
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df["volume"].ewm(span=12, adjust=False).mean()
        vema26 = df["volume"].ewm(span=26, adjust=False).mean()
        vdiff = vema12 - vema26
        vdea = vdiff.ewm(span=9, adjust=False).mean()
        result = vdiff - vdea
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
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_ewm_alpha as _rewm,
        )

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        vema12 = _rewm(ctx.volume, ctx.gl, 2.0 / 13.0, 1).to_numpy(dtype=float)
        vema26 = _rewm(ctx.volume, ctx.gl, 2.0 / 27.0, 1).to_numpy(dtype=float)
        vdiff = vema12 - vema26
        vdea = _rewm(vdiff, ctx.gl, 2.0 / 10.0, 1).to_numpy(dtype=float)
        return vec_to_wide(vdiff - vdea, ctx, symbols, start_date, self.name, **kwargs)


__all__ = [
    "ARBRFactor",
    "ARFactor",
    "AverageTurnover20dFactor",
    "AverageTurnover60dFactor",
    "AverageTurnover120dFactor",
    "BRFactor",
    "MAWVADFactor",
    "TurnoverVolatilityFactor",
    "VDEAFactor",
    "VDIFFFactor",
    "VMACDFactor",
    "VRFactor",
    "WVADFactor",
]
