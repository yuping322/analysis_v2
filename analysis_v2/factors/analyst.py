"""
分析师一致预期因子
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry


@FactorRegistry.register(
    "analyst_eps_growth", aliases=["analyst_eps_growth", "预期EPS增长"]
)
class AnalystEpsGrowthFactor(FactorBase):
    """分析师一致预期 EPS 增长率因子"""

    name = "analyst_eps_growth"
    category = "sentiment"
    description = "分析师一致预期下一年度 EPS 增长率"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps_mean)，按年份字段过滤\n"
        "构造/计算方法：\n"
        "1. 获取分析师预测的EPS共识值\n"
        "2. 预期增长率 = (预测EPS - 当前EPS) / |当前EPS| × 100%\n"
        "注：反映市场对盈利增长的预期\n"
        "经济含义：分析师一致预期的下一年度EPS相对于本年度的增长率\n"
        "符号处理/解读：正值表示市场预期盈利增长，负值表示预期下降\n"
        "缺失处理：当年或下年预测数据缺失时返回空序列；当前EPS过小（<1e-6）时返回NaN\n"
        "使用场景/局限：用于衡量市场一致盈利预期，是成长因子的重要组成部分"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_analyst_forecast(symbol)
        if df.empty or "eps_mean" not in df.columns:
            return pd.Series(dtype=float)

        if "year" not in df.columns and "report_date" in df.columns:
            df = df.copy()
            df["year"] = pd.to_datetime(df["report_date"]).dt.year

        ref_date = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        current_year = ref_date.year
        if "year" not in df.columns:
            return pd.Series(dtype=float)
        y1 = df[df["year"] == current_year]
        y2 = df[df["year"] == current_year + 1]

        if y1.empty or y2.empty:
            return pd.Series(dtype=float)

        eps1 = y1["eps_mean"].iloc[0]
        eps2 = y2["eps_mean"].iloc[0]

        eps1_abs = np.abs(eps1)
        if eps1_abs < 1e-6:
            growth = np.nan
        else:
            growth = (eps2 - eps1) / eps1_abs

        ref_date_norm = (
            pd.Timestamp(end_date).normalize()
            if end_date
            else pd.Timestamp.now().normalize()
        )
        return pd.Series([growth], index=[ref_date_norm])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result


@FactorRegistry.register(
    "analyst_consensus_strength", aliases=["analyst_consensus_strength", "预期一致度"]
)
class AnalystConsensusStrengthFactor(FactorBase):
    """分析师预测一致度因子 (1 - (Max-Min)/Mean)"""

    name = "analyst_consensus_strength"
    category = "sentiment"
    description = "分析师预测一致度：1 - (最高价-最低价)/均值"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps_mean, eps_max, eps_min)\n"
        "构造/计算方法：1 - (最高预测-最低预测) / |预测均值|，值越接近1表示分析师分歧越小\n"
        "经济含义：分析师预测一致度，衡量市场对该股票盈利预期的分歧程度\n"
        "符号处理/解读：值越接近1表示分析师观点越一致；越低表示分歧越大\n"
        "缺失处理：eps_mean为0或最大值/最小值字段缺失时返回空序列\n"
        "使用场景/局限：用于衡量市场预期不确定性，分歧大往往意味着未来波动性高"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_analyst_forecast(symbol)
        if df.empty:
            return pd.Series(dtype=float)

        if "year" not in df.columns and "report_date" in df.columns:
            df = df.copy()
            df["year"] = pd.to_datetime(df["report_date"]).dt.year

        ref_date = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        current_year = ref_date.year
        if "year" in df.columns:
            y = df[df["year"] == current_year]
            if y.empty:
                y = df.iloc[0:1]
        else:
            y = df.iloc[0:1]

        row = y.iloc[0]
        mean_val = row["eps_mean"]
        if mean_val == 0 or np.isnan(mean_val):
            return pd.Series(dtype=float)

        if "eps_max" in row and "eps_min" in row:
            spread = row["eps_max"] - row["eps_min"]
            strength = 1 - spread / np.abs(mean_val)
        else:
            strength = np.nan

        ref_date_norm = (
            pd.Timestamp(end_date).normalize()
            if end_date
            else pd.Timestamp.now().normalize()
        )
        return pd.Series([strength], index=[ref_date_norm])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result
