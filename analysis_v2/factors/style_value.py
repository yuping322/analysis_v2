"""
估值因子模块

实现：
- market_cap                总市值
- circulating_market_cap    流通市值
- pe_ratio                  市盈率
- pb_ratio                  市净率
- ps_ratio                  市销率
- pcf_ratio                 市现率
- turnover_ratio            换手率
- capitalization            总股本
- circulating_cap           流通股本
- natural_log_of_market_cap 市值对数
- cube_of_size              规模立方（正交化：residuals(z^3~z)，z=zscore(ln(market_cap))）

数据通过 AbstractDataSource 抽象接口获取：
- get_valuation() → pe_ratio, pb_ratio, ps_ratio, pcf_ratio, market_cap, circulating_market_cap
- get_stock_daily() → OHLCV + turnover_rate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core.config import FACTOR_FALLBACK_COUNT
from analysis_v2.core.utils import safe_divide

from .base import FactorBase, FactorRegistry


def _validate_valuation_data(df: pd.DataFrame, symbol: str) -> dict:
    """验证估值数据质量。"""
    result: dict = {
        "is_valid": True,
        "issues": [],
        "message": "",
        "data_count": len(df) if df is not None else 0,
        "missing_rate": {},
    }

    if df is None or df.empty:
        result["is_valid"] = False
        result["issues"].append("empty_data")
        result["message"] = f"{symbol}: 数据为空"
        return result

    required_cols = ["pe_ratio", "pb_ratio", "market_cap"]
    for col in required_cols:
        if col in df.columns:
            missing_rate = df[col].isna().sum() / len(df)
            result["missing_rate"][col] = missing_rate
            if missing_rate > 0.5:
                result["issues"].append(f"high_missing_{col}")
                result["is_valid"] = False
        else:
            result["issues"].append(f"missing_col_{col}")

    if "pe_ratio" in df.columns:
        pe = df["pe_ratio"].dropna()
        if len(pe) > 0:
            negative_pe_count = (pe < 0).sum()
            extreme_pe_count = (pe > 500).sum()
            if negative_pe_count > len(pe) * 0.3:
                result["issues"].append("excessive_negative_pe")
            if extreme_pe_count > len(pe) * 0.1:
                result["issues"].append("excessive_extreme_pe")

    if "pb_ratio" in df.columns:
        pb = df["pb_ratio"].dropna()
        if len(pb) > 0:
            invalid_pb_count = ((pb < -5) | (pb > 50)).sum()
            if invalid_pb_count > len(pb) * 0.1:
                result["issues"].append("invalid_pb_range")

    if "market_cap" in df.columns:
        mc = df["market_cap"].dropna()
        if len(mc) > 0:
            zero_mc_count = (mc <= 0).sum()
            if zero_mc_count > 0:
                result["issues"].append("zero_market_cap")

    if result["issues"]:
        result["message"] = f"{symbol}: 发现 {len(result['issues'])} 个数据质量问题"

    return result


def _light_validate(df: pd.DataFrame) -> pd.DataFrame:
    """轻量验证，只处理极端异常值（用于单股 compute 模式）"""
    if df is None or df.empty:
        return df
    df = df.copy()
    if "pe_ratio" in df.columns:
        df.loc[(df["pe_ratio"] < -100) | (df["pe_ratio"] > 1000), "pe_ratio"] = np.nan
    if "pb_ratio" in df.columns:
        df.loc[(df["pb_ratio"] < -10) | (df["pb_ratio"] > 100), "pb_ratio"] = np.nan
    if "market_cap" in df.columns:
        df.loc[df["market_cap"] <= 0, "market_cap"] = np.nan
    if "circulating_market_cap" in df.columns:
        df.loc[df["circulating_market_cap"] <= 0, "circulating_market_cap"] = np.nan
    return df


def _clean_valuation_data(df: pd.DataFrame) -> pd.DataFrame:
    """清理估值数据中的异常值。"""
    if df is None or df.empty:
        return df

    df = df.copy()

    if "pe_ratio" in df.columns:
        df.loc[df["pe_ratio"] < -100, "pe_ratio"] = np.nan
        df.loc[df["pe_ratio"] > 1000, "pe_ratio"] = np.nan

    if "pb_ratio" in df.columns:
        df.loc[df["pb_ratio"] < -10, "pb_ratio"] = np.nan
        df.loc[df["pb_ratio"] > 100, "pb_ratio"] = np.nan

    if "market_cap" in df.columns:
        df.loc[df["market_cap"] <= 0, "market_cap"] = np.nan

    if "circulating_market_cap" in df.columns:
        df.loc[df["circulating_market_cap"] <= 0, "circulating_market_cap"] = np.nan

    if "ps_ratio" in df.columns:
        df.loc[df["ps_ratio"] < -50, "ps_ratio"] = np.nan
        df.loc[df["ps_ratio"] > 500, "ps_ratio"] = np.nan

    if "pcf_ratio" in df.columns:
        df.loc[df["pcf_ratio"] < -100, "pcf_ratio"] = np.nan
        df.loc[df["pcf_ratio"] > 1000, "pcf_ratio"] = np.nan

    return df


@FactorRegistry.register("market_cap", aliases=["market_cap", "MCAP", "总市值"])
class MarketCapFactor(FactorBase):
    name = "market_cap"
    category = "valuation"
    description = "总市值（亿元）"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 market_cap 列\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：公司总市值 = 收盘价 × 总股本，反映公司整体规模\n"
        "符号处理/解读：正值，值越大公司规模越大，属于规模类因子\n"
        "缺失处理：缺失时通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：常用于市值分层、风格划分；受股价波动影响，且含非流通部分\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["market_cap"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "market_cap" not in df.columns:
                continue
            result[sym] = df["market_cap"].astype(float)
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register(
    "circulating_market_cap", aliases=["circulating_market_cap", "CMCAP", "流通市值"]
)
class CirculatingMarketCapFactor(FactorBase):
    name = "circulating_market_cap"
    category = "valuation"
    description = "流通市值（亿元）"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 circulating_market_cap 列\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：流通市值 = 收盘价 × 流通股本，反映二级市场可交易部分的规模\n"
        "符号处理/解读：正值，值越大流通规模越大\n"
        "缺失处理：缺失时通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：比总市值更贴近实际可交易规模；流通市值数据更新频率依赖于估值数据披露\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "circulating_market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["circulating_market_cap"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "circulating_market_cap" not in df.columns:
                continue
            result[sym] = df["circulating_market_cap"].astype(float)
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register("pe_ratio", aliases=["pe_ratio", "PE", "市盈率"])
class PERatioFactor(FactorBase):
    name = "pe_ratio"
    category = "valuation"
    description = "市盈率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pe_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股收益，衡量投资者为每单位盈利支付的价格\n"
        "符号处理/解读：正值越高估，负值表示亏损；因子值本身可正可负\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：经典估值指标，但盈利波动大或为负时失去参考意义；需结合行业和增长预期使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "pe_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["pe_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "pe_ratio" not in df.columns:
                continue
            result[sym] = df["pe_ratio"].astype(float)
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register("pb_ratio", aliases=["pb_ratio", "PB", "市净率"])
class PBRatioFactor(FactorBase):
    name = "pb_ratio"
    category = "valuation"
    description = "市净率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pb_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股净资产，衡量市场对公司净资产的定价倍数\n"
        "符号处理/解读：正值，PB < 1 表示折价（破净），PB > 1 表示溢价\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：适用于重资产行业（银行、地产），轻资产或高科技行业参考价值有限\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "pb_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["pb_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "pb_ratio" not in df.columns:
                continue
            result[sym] = df["pb_ratio"].astype(float)
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register("ps_ratio", aliases=["ps_ratio", "PS", "市销率"])
class PSRatioFactor(FactorBase):
    name = "ps_ratio"
    category = "valuation"
    description = "市销率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 ps_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股营业收入，衡量市场为每单位收入支付的价格\n"
        "符号处理/解读：正值，值越低估值越低；极少出现负值\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：适用于盈利为负或波动大的公司（如成长股、周期股）；无法反映成本控制能力\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "ps_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["ps_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "ps_ratio" not in df.columns:
                continue
            result[sym] = df["ps_ratio"].astype(float)
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register("pcf_ratio", aliases=["pcf_ratio", "PCF", "市现率"])
class PCFRatioFactor(FactorBase):
    name = "pcf_ratio"
    category = "valuation"
    description = "市现率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pcf_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股经营性现金流，衡量市场为每单位现金流支付的价格\n"
        "符号处理/解读：正值，值越低估值越低；负值表示经营性现金流为负\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：比 PE 更难被会计操纵，适用于现金流稳定的行业；但现金流波动大的公司参考价值有限\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "pcf_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["pcf_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "pcf_ratio" not in df.columns:
                continue
            result[sym] = df["pcf_ratio"].astype(float)
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register(
    "turnover_ratio", aliases=["turnover_ratio", "turnover", "换手率"]
)
class TurnoverRatioFactor(FactorBase):
    name = "turnover_ratio"
    category = "valuation"
    description = "换手率（%）"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily() 获取 turnover_rate 列（前复权）\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：一定时间内股票转手买卖的频率，反映市场流动性和交投活跃度\n"
        "符号处理/解读：正值百分比，值越高流动性越好、交易越活跃\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：用于衡量流动性风险和市场情绪；极端高换手可能伴随操纵或过热\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)

        series = df["turnover_rate"].astype(float)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=fetch_count,
            adjust="qfq",
        )
        turnover_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "turnover_rate" not in df.columns:
                continue
            turnover_list.append(df["turnover_rate"].astype(float).rename(sym))
        if not turnover_list:
            return pd.DataFrame()
        out = pd.concat(turnover_list, axis=1, join="outer")
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register("capitalization", aliases=["capitalization", "总股本"])
class CapitalizationFactor(FactorBase):
    name = "capitalization"
    category = "valuation"
    description = "总股本（亿股）"
    detail = (
        "数据来源：从 get_valuation() 获取 market_cap，从 get_stock_daily() 获取 close\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：公司发行的全部股份数量，含流通股和限售股\n"
        "符号处理/解读：正值，值越大股本规模越大\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：用于计算市值和每股指标；总股本变动（增发、回购）会导致序列跳变\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )

        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        daily_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )

        if val_df.empty or daily_df.empty:
            return pd.Series(dtype=float)

        if "market_cap" not in val_df.columns or "close" not in daily_df.columns:
            return pd.Series(dtype=float)

        # 使用轻量验证替代复杂校验
        val_df = _light_validate(val_df)

        mc = val_df["market_cap"].astype(float)
        close = daily_df["close"].astype(float)

        common_idx = mc.index.intersection(close.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        mc = mc.loc[common_idx]
        close = close.loc[common_idx]

        cap = safe_divide(mc, close)

        if end_date:
            cap = cap[cap.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            cap = cap.tail(count)

        return cap

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=fetch_count,
            adjust="none",
        )
        result = {}
        for sym in symbols:
            val = all_val.get(sym)
            daily = all_daily.get(sym)
            if val is None or val.empty or daily is None or daily.empty:
                continue
            if "market_cap" not in val.columns or "close" not in daily.columns:
                continue
            val = _light_validate(val)
            mc = val["market_cap"].astype(float)
            mc = mc.where(mc > 0, np.nan)
            close = daily["close"].astype(float)
            common = mc.index.intersection(close.index)
            if len(common) == 0:
                continue
            result[sym] = safe_divide(mc.loc[common], close.loc[common])
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register("circulating_cap", aliases=["circulating_cap", "流通股本"])
class CirculatingCapFactor(FactorBase):
    name = "circulating_cap"
    category = "valuation"
    description = "流通股本（亿股）"
    detail = (
        "数据来源：从 get_valuation() 获取 circulating_market_cap，从 get_stock_daily() 获取 close\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：可以在二级市场自由交易的股份数量\n"
        "符号处理/解读：正值，值越大流通股本越多\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：用于计算流通市值和流动性指标；解禁、增发等事件会导致序列跳变\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )

        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        daily_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )

        if val_df.empty or daily_df.empty:
            return pd.Series(dtype=float)

        if (
            "circulating_market_cap" not in val_df.columns
            or "close" not in daily_df.columns
        ):
            return pd.Series(dtype=float)

        # 使用轻量验证替代复杂校验
        val_df = _light_validate(val_df)

        cmc = val_df["circulating_market_cap"].astype(float)
        close = daily_df["close"].astype(float)

        common_idx = cmc.index.intersection(close.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cmc = cmc.loc[common_idx]
        close = close.loc[common_idx]

        cap = safe_divide(cmc, close)

        if end_date:
            cap = cap[cap.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            cap = cap.tail(count)

        return cap

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=fetch_count,
            adjust="none",
        )
        result = {}
        for sym in symbols:
            val = all_val.get(sym)
            daily = all_daily.get(sym)
            if val is None or val.empty or daily is None or daily.empty:
                continue
            if "circulating_market_cap" not in val.columns:
                continue
            if "close" not in daily.columns:
                continue
            val = _light_validate(val)
            cmc = val["circulating_market_cap"].astype(float)
            cmc = cmc.where(cmc > 0, np.nan)
            close = daily["close"].astype(float)
            common = cmc.index.intersection(close.index)
            if len(common) == 0:
                continue
            result[sym] = safe_divide(cmc.loc[common], close.loc[common])
        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register(
    "natural_log_of_market_cap",
    aliases=["natural_log_of_market_cap", "ln_market_cap", "市值对数"],
)
class NaturalLogOfMarketCapFactor(FactorBase):
    name = "natural_log_of_market_cap"
    category = "valuation"
    description = "市值对数 (size 因子的别名引用)"
    detail = (
        "数据来源：委托给 size 因子，由 FactorRegistry.get('size') 获取后调用其 compute\n"
        "构造/计算方法：ln(market_cap)，取总市值的自然对数\n"
        "经济含义：与 size 因子一致，即 ln(总市值)，常用于横截面回归中正交化处理\n"
        "符号处理/解读：正值，取对数后分布更接近正态，极端值影响减弱\n"
        "缺失处理：完全依赖 size 因子的缺失处理逻辑\n"
        "使用场景/局限：主要用于其他因子的正交化和标准化处理，不适合单独作为选股信号\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        size_factor = FactorRegistry.get("size")
        if size_factor is None:
            return pd.Series(dtype=float)
        return size_factor.compute(symbol, end_date=end_date, **kwargs)


@FactorRegistry.register("cube_of_size", aliases=["cube_of_size", "规模立方"])
class CubeOfSizeFactor(FactorBase):
    name = "cube_of_size"
    category = "valuation"
    description = "规模立方 (正交化：residuals(z^3~z)，z=zscore(ln(market_cap)))"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 market_cap 列\n"
        "构造/计算方法：ln(market_cap)³，横截面正交化 residuals(z³ ~ z)，其中 z = zscore(ln(market_cap))\n"
        "经济含义：ln(市值)³ 的非线性项，正交化后反映剔除 size 线性影响后的规模非线性特征\n"
        "符号处理/解读：原始立方值符号与 ln(market_cap) 一致；正交化后残差围绕零波动\n"
        "缺失处理：market_cap <= 0 或缺失时返回 NaN，空数据返回空 Series\n"
        "使用场景/局限：用于捕捉市值因子的非线性暴露，常用于 Barra 风格因子体系中的非线性规模因子\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["market_cap"].astype(float)

        valid = series > 0
        result = pd.Series(dtype=float, index=series.index)
        ln_mc = np.log(series[valid])
        result[valid] = ln_mc**3  # raw cube; cross-sectional orthogonalization
        # is applied in FactorComputer._compute_size_derived_factors()
        result[~valid] = np.nan

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


__all__ = [
    "CapitalizationFactor",
    "CirculatingCapFactor",
    "CirculatingMarketCapFactor",
    "CubeOfSizeFactor",
    "MarketCapFactor",
    "NaturalLogOfMarketCapFactor",
    "PBRatioFactor",
    "PCFRatioFactor",
    "PERatioFactor",
    "PSRatioFactor",
    "TurnoverRatioFactor",
]
