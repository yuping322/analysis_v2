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

from typing import Any

import numpy as np
import pandas as pd

from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry
from .style_quality import (
    _apply_filter,
    _calc_ttm,
    _get_col,
    _normalize_balance,
    _normalize_income,
)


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


def _valuation_fast_path(  # noqa: PLR0911
    col: str,
    data_source: Any,
    symbols: list[str],
    end_date: str | None,
    start_date: str | None,
    **kwargs: Any,
) -> pd.DataFrame | None:
    """估值因子 compute_batch 快路径：跳过 PanelContext，直接批量读 valuation 表。

    Returns None 表示未走快路径（调用方应回退到 ctx.val() 路径）；
    Returns DataFrame 表示已完成（index=date, columns=symbols）。
    """
    try:
        raw = data_source.get_valuation(symbols, start_date=None, end_date=end_date)
    except Exception:
        return None

    if raw is None:
        return None
    if isinstance(raw, pd.DataFrame) and not raw.empty:
        if col not in raw.columns:
            return None
        df = _clean_valuation_data(raw)
        if "symbol" not in df.columns or "date" not in df.columns:
            return None
        if col not in df.columns:
            return None
        df = df[["date", "symbol", col]].dropna(subset=[col])
        if df.empty:
            return pd.DataFrame()
        df["date"] = pd.to_datetime(df["date"])
        out = df.pivot(index="date", columns="symbol", values=col)
        present = set(out.columns)
        for s in symbols:
            if s not in present:
                out[s] = np.nan
        out = out.reindex(columns=symbols)
        return out.sort_index()
    if isinstance(raw, dict):
        parts: dict[str, pd.Series] = {}
        for sym, sym_df in raw.items():
            if sym_df is None or sym_df.empty:
                continue
            sym_df = _clean_valuation_data(sym_df)
            if col not in sym_df.columns:
                continue
            ser = sym_df[col].astype(float)
            if end_date:
                ser = ser[ser.index <= pd.Timestamp(end_date)]
            parts[sym] = ser
        if not parts:
            return pd.DataFrame()
        wide = pd.DataFrame(parts)
        for s in symbols:
            if s not in wide.columns:
                wide[s] = np.nan
        return wide.reindex(columns=symbols).sort_index()
    return None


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
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if _ctx is None:
            fast = _valuation_fast_path(
                "market_cap", self.data_source, symbols, end_date, start_date, **kwargs
            )
            if fast is not None:
                return fast
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        result = ctx.val("market_cap")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if _ctx is None:
            fast = _valuation_fast_path(
                "circulating_market_cap",
                self.data_source,
                symbols,
                end_date,
                start_date,
                **kwargs,
            )
            if fast is not None:
                return fast
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        result = ctx.val("circulating_market_cap")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if _ctx is None:
            fast = _valuation_fast_path(
                "pe_ratio", self.data_source, symbols, end_date, start_date, **kwargs
            )
            if fast is not None:
                return fast
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        result = ctx.val("pe_ratio")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if _ctx is None:
            fast = _valuation_fast_path(
                "pb_ratio", self.data_source, symbols, end_date, start_date, **kwargs
            )
            if fast is not None:
                return fast
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        result = ctx.val("pb_ratio")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        count = kwargs.get("count", 500)
        df = self.data_source.get_valuation(symbol, end_date=end_date, count=count)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "ps_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["ps_ratio"].astype(float)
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
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if _ctx is None:
            fast = _valuation_fast_path(
                "ps_ratio", self.data_source, symbols, end_date, start_date, **kwargs
            )
            if fast is not None:
                return fast
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        result = ctx.val("ps_ratio")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if _ctx is None:
            fast = _valuation_fast_path(
                "pcf_ratio", self.data_source, symbols, end_date, start_date, **kwargs
            )
            if fast is not None:
                return fast
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        result = ctx.val("pcf_ratio")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
            include_valuation=True,
            **kwargs,
        )
        result = ctx.turnover_rate
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

        _validate_valuation_data(val_df, symbol)
        val_df = _clean_valuation_data(val_df)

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
            include_valuation=True,
            **kwargs,
        )
        mc = ctx.val("market_cap")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ctx.close != 0, mc / ctx.close, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

        _validate_valuation_data(val_df, symbol)
        val_df = _clean_valuation_data(val_df)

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
            include_valuation=True,
            **kwargs,
        )
        cmc = ctx.val("circulating_market_cap")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ctx.close != 0, cmc / ctx.close, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        size_factor = FactorRegistry.get_or_none("size")
        if size_factor is None:
            return pd.Series(dtype=float)
        return size_factor.compute(symbol, end_date=end_date, **kwargs)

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
            include_valuation=True,
            **kwargs,
        )
        mc = ctx.val("market_cap")
        result = np.where(mc > 0, np.log(mc), np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
            include_valuation=True,
            **kwargs,
        )
        mc = ctx.val("market_cap")
        valid = mc > 0
        result = np.full_like(mc, np.nan, dtype=float)
        ln_mc_arr = np.full_like(mc, np.nan, dtype=float)
        ln_mc_arr[valid] = np.log(mc[valid])

        # Cross-sectional zscore + OLS orthogonalisation per date
        # References: size_derived.py _ols_residual, Barra CNE5 size factor
        from analysis_v2.factors.size_derived import _ols_residual

        n_dates = ln_mc_arr.shape[0]
        for i in range(n_dates):
            row = ln_mc_arr[i]
            row_valid = ~np.isnan(row)
            if row_valid.sum() < 5:
                continue
            z = (row[row_valid] - row[row_valid].mean()) / (
                row[row_valid].std() + 1e-12
            )
            result[i, row_valid] = _ols_residual(z)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ebit_to_ev",
    aliases=["ebit_ev", "EBIT_EV", "企业倍数", "EBIT/EV"],
)
class EbitToEvFactor(FactorBase):
    """EBIT/EV 企业价值倍数因子

    企业价值倍数 (Enterprise Multiple) = EBIT / Enterprise Value
    其中，EV = 市值 + 净负债 = market_cap + (长期借款 + 短期借款 + 应付债券 - 货币资金)
    EBIT ≈ 营业利润 (operating_profit)

    Reference:
    - Loughran & Wellman (2011), "New Evidence on the Relation Between the Enterprise
      Multiple and Average Stock Returns"
    """

    name = "ebit_to_ev"
    category = "value"
    description = "EBIT/EV 企业价值倍数 = EBIT / (市值 + 净负债)"
    detail = (
        "数据来源：从 self.data_source.get_financial 获取利润表和资产负债表的季度数据，"
        "从 get_valuation 获取市值数据\n"
        "构造/计算方法：\n"
        "1. EBIT ≈ 营业利润（operating_profit，来自利润表）\n"
        "2. TTM EBIT = Σ 过去4个季度的营业利润\n"
        "3. 净负债 = 长期借款 + 短期借款 + 应付债券 - 货币资金（来自资产负债表）\n"
        "4. EV = 总市值 + 净负债\n"
        "5. EBIT/EV = TTM_EBIT / EV\n"
        "经济含义：Loughran-Wellman 提出的改进估值指标，比 PE/PB 更能反映企业真实价值\n"
        "符号处理/解读：正值越高表示盈利相对企业价值越便宜\n"
        "缺失处理：财务数据不足时返回空 Series\n"
        "使用场景/局限：用于价值投资选股，与 GP/A 结合使用效果更佳\n"
    )
    min_history = 0
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        # EBIT ≈ operating_profit (营业利润)
        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)
        ttm_ebit = _calc_ttm(op_profit)

        # Net debt from balance sheet
        long_debt = _get_col(balance, ["long_term_debt", "长期借款"])
        short_loan = _get_col(balance, ["short_term_loan", "短期借款"])
        bonds_pay = _get_col(balance, ["bonds_payable", "应付债券"])
        cash = _get_col(balance, ["cash_equivalents", "货币资金"])

        zero = pd.Series(0.0, index=balance.index)
        net_debt = (
            (long_debt if long_debt is not None else zero)
            + (short_loan if short_loan is not None else zero)
            + (bonds_pay if bonds_pay is not None else zero)
            - (cash if cash is not None else zero)
        )

        common = ttm_ebit.index.intersection(net_debt.index)
        if len(common) < 1:
            return pd.Series(dtype=float)
        ttm_ebit = ttm_ebit.loc[common]
        net_debt = net_debt.loc[common]

        # Get market_cap at/near quarter-end dates
        start_dt = common[0].strftime("%Y-%m-%d")
        val = self.data_source.get_valuation(
            symbol, start_date=start_dt, end_date=end_date
        )
        if val.empty:
            return pd.Series(dtype=float)
        mc = val["market_cap"].reindex(common, method="ffill")
        if mc.isna().all():
            return pd.Series(dtype=float)

        ev = mc + net_debt
        valid = (ev > 0) & (ttm_ebit.notna())
        result = pd.Series(np.nan, index=common)
        result[valid] = ttm_ebit[valid] / ev[valid]
        result = result.clip(lower=-10, upper=10)
        return _apply_filter(result, end_date, **kwargs)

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
    "CapitalizationFactor",
    "CirculatingCapFactor",
    "CirculatingMarketCapFactor",
    "CubeOfSizeFactor",
    "EbitToEvFactor",
    "MarketCapFactor",
    "NaturalLogOfMarketCapFactor",
    "PBRatioFactor",
    "PCFRatioFactor",
    "PERatioFactor",
    "PSRatioFactor",
    "TurnoverRatioFactor",
]
