"""
分析师一致预期因子
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("analyst_eps_growth", aliases=["analyst_eps_growth", "预期EPS增长"])
class AnalystEpsGrowthFactor(FactorBase):
    """分析师一致预期 EPS 增长率因子"""

    name = "analyst_eps_growth"
    category = "analyst"
    description = "分析师一致预期下一年度 EPS 增长率"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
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
        
        ref_date_norm = pd.Timestamp(end_date).normalize() if end_date else pd.Timestamp.now().normalize()
        return pd.Series([growth], index=[ref_date_norm])


@FactorRegistry.register("analyst_consensus_strength", aliases=["analyst_consensus_strength", "预期一致度"])
class AnalystConsensusStrengthFactor(FactorBase):
    """分析师预测一致度因子 (1 - (Max-Min)/Mean)"""

    name = "analyst_consensus_strength"
    category = "analyst"
    description = "分析师预测一致度：1 - (最高价-最低价)/均值"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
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

        ref_date_norm = pd.Timestamp(end_date).normalize() if end_date else pd.Timestamp.now().normalize()
        return pd.Series([strength], index=[ref_date_norm])
