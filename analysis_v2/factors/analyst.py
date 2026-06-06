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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        eps_mean = ctx.analyst("eps_mean")
        dates = ctx.daily["date"].values
        years = pd.to_datetime(dates).year
        n = len(eps_mean)
        result = np.full(n, np.nan, dtype=float)
        ng = int(ctx.gl.max()) + 1 if n > 0 else 0
        for g in range(ng):
            mask = ctx.gl == g
            if not mask.any():
                continue
            idx = np.where(mask)[0]
            sym_eps = eps_mean[idx]
            sym_years = years[idx]
            unique_years = np.unique(sym_years)
            for y in unique_years:
                y_mask = sym_years == y
                y_idx = idx[y_mask]
                next_y_idx = idx[sym_years == y + 1]
                if len(y_idx) > 0 and len(next_y_idx) > 0:
                    eps_cur = sym_eps[sym_years == y]
                    eps_next = sym_eps[sym_years == y + 1]
                    if len(eps_cur) > 0 and len(eps_next) > 0:
                        eps1 = eps_cur[-1]
                        eps2 = eps_next[-1]
                        eps1_abs = np.abs(eps1)
                        if eps1_abs >= 1e-6:
                            growth = (eps2 - eps1) / eps1_abs
                        else:
                            growth = np.nan
                        result[y_idx] = growth
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        eps_mean = ctx.analyst("eps_mean")
        eps_max = ctx.analyst("eps_max")
        eps_min = ctx.analyst("eps_min")
        with np.errstate(divide="ignore", invalid="ignore"):
            spread = eps_max - eps_min
            strength = np.where(
                eps_mean != 0,
                1 - spread / np.abs(eps_mean),
                np.nan,
            )
        return vec_to_wide(strength, ctx, symbols, start_date, self.name, **kwargs)
