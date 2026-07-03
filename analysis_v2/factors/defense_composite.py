"""
复合得分因子 — 来自 evaluate_defense_alpha_theme.py

因子:
    defense_composite: 综合防御得分（质量+估值+低波+分红）
    defense_composite_z: z-score 版本
    growth_composite: 成长复合得分（yoy_* 因子合成）
    growth_composite_z: z-score 版本
    macro_composite: 宏观敏感度得分
    macro_composite_z: z-score 版本

依赖:
    - defense_composite: defense_*/value_*/dividend_* 因子
    - growth_composite: yoy_* 因子（从 financial parquet 加载）
    - macro_composite: macro_* 因子
"""

from __future__ import annotations

import glob
import logging
import pathlib
import warnings

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


# ── 1. defense_composite ──────────────────────────────────────


@FactorRegistry.register("defense_composite", aliases=["DEFENSE_COMPOSITE"])
class DefenseCompositeFactor(FactorBase):
    """综合防御得分 — 质量+估值+低波+分红 四个子维度的等权平均。

    每个子维度取截面 percentile rank 后平均。
    """

    name = "defense_composite"
    category = "defense_composite"
    description = "综合防御得分 — 质量+估值+低波+分红 等权合成"
    min_history = 110

    # 质量因子
    _QUALITY = ["defense_profitability", "defense_price_stability",
                 "defense_quality_raw", "defense_accrual_proxy"]
    # 估值因子
    _VALUE = ["value_earnings_yield", "value_book_to_price",
              "value_ps_inv", "value_pcf_inv"]
    # 低波因子
    _LOW_VOL = ["defense_price_stability"]
    # 分红因子
    _DIVIDEND = ["dividend_quality", "dividend_yield_ttm", "dividend_stability"]

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """单只股票近似: 时间序列 rank 后平均。"""
        count = kwargs.get("count") or 500
        # Try to get a time series from sub-factors
        from .strategy_a import DefenseProfitabilityFactor, DefensePriceStabilityFactor, DefenseQualityRawFactor
        sub_series = []
        for f_cls in [DefenseProfitabilityFactor, DefensePriceStabilityFactor, DefenseQualityRawFactor]:
            try:
                s = f_cls(name=f_cls.name, data_source=self.data_source).compute(
                    symbol, end_date=end_date, count=count
                )
                if not s.empty and s.notna().sum() > 5:
                    sub_series.append(s.rank(pct=True))
            except Exception:
                continue
        if len(sub_series) < 2:
            return pd.Series(dtype=float)
        result = pd.concat(sub_series, axis=1).mean(axis=1)
        return result


# ── 2. defense_composite_z ────────────────────────────────────


@FactorRegistry.register("defense_composite_z", aliases=["DEFENSE_COMPOSITE_Z"])
class DefenseCompositeZFactor(FactorBase):
    """defense_composite 的截面 z-score 版本。"""

    name = "defense_composite_z"
    category = "defense_composite"
    description = "综合防御得分 z-score"
    min_history = 110

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count") or 500
        # Use same sub-factor approach as DefenseCompositeFactor
        dc = DefenseCompositeFactor(name="defense_composite", data_source=self.data_source).compute(
            symbol, end_date=end_date, count=count
        )
        if dc.empty or dc.notna().sum() < 5:
            return pd.Series(dtype=float)
        mean = dc.mean()
        std = dc.std()
        if std == 0 or np.isnan(std):
            return pd.Series(dtype=float, index=dc.index)
        return (dc - mean) / std


# ── 3. growth_composite ───────────────────────────────────────


@FactorRegistry.register("growth_composite", aliases=["GROWTH_COMPOSITE"])
class GrowthCompositeFactor(FactorBase):
    """成长复合得分 — 从 financial parquet 加载 yoy_* 因子后截面 rank 平均。

    依赖: data_cache/factors/**/factors_financial.parquet
    """

    name = "growth_composite"
    category = "defense_composite"
    description = "成长复合得分 — yoy_* 因子截面 rank 平均"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        # Simplified single-stock: load yoy data for symbol
        count = kwargs.get("count") or 500
        base = pathlib.Path(FACTOR_CACHE_DIR)
        fin_fp = sorted(glob.glob(str(base / "**/factors_financial.parquet"), recursive=True))
        if not fin_fp:
            return pd.Series(dtype=float)
        dfs = []
        for f in fin_fp:
            try:
                df = pd.read_parquet(f)
                if not df.empty and df["date"].dtype == "object":
                    df["date"] = pd.to_datetime(df["date"])
                dfs.append(df)
            except Exception:
                pass
        if not dfs:
            return pd.Series(dtype=float)
        fdf = pd.concat(dfs, ignore_index=True)
        yoy_cols = [c for c in fdf.columns if c.startswith("yoy_")]
        if not yoy_cols:
            return pd.Series(dtype=float)
        fdf["symbol"] = fdf["symbol"].str.lower()
        sym = symbol.lower().strip()
        sub = fdf[fdf["symbol"] == sym].set_index("date").sort_index()
        if sub.empty or sub[yoy_cols].dropna(how="all").empty:
            return pd.Series(dtype=float)
        result = sub[yoy_cols].mean(axis=1)
        if end_date is not None:
            result = result[result.index <= pd.Timestamp(end_date)]
        if count:
            result = result.iloc[-count:]
        return result


# ── 4. growth_composite_z ─────────────────────────────────────


@FactorRegistry.register("growth_composite_z", aliases=["GROWTH_COMPOSITE_Z"])
class GrowthCompositeZFactor(FactorBase):
    """growth_composite 的 z-score 版本。"""

    name = "growth_composite_z"
    category = "defense_composite"
    description = "成长复合得分 z-score"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        gc = GrowthCompositeFactor(name="growth_composite", data_source=self.data_source).compute(
            symbol, end_date=end_date, **kwargs
        )
        if gc.empty or gc.notna().sum() < 5:
            return pd.Series(dtype=float)
        mean = gc.mean()
        std = gc.std()
        if std == 0 or np.isnan(std):
            return pd.Series(dtype=float, index=gc.index)
        return (gc - mean) / std


# ── 5. macro_composite ────────────────────────────────────────


@FactorRegistry.register("macro_composite", aliases=["MACRO_COMPOSITE"])
class MacroCompositeFactor(FactorBase):
    """宏观敏感度得分 — 低利率敏感度(+), 高beta(-)。

    合成: defensive_composite(正向) + (-macro_rate/spread/shibor_beta).
    """

    name = "macro_composite"
    category = "defense_composite"
    description = "宏观敏感度综合得分"
    min_history = 120

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        # Single-stock: relies on pre-computed macro factors
        count = kwargs.get("count") or 500
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        # Return empty — macro composites require cross-sectional data
        logger.debug(f"macro_composite requires cross-sectional data; {symbol} returns NaN")
        return pd.Series(dtype=float, index=_trim_result(df["close"], None).index)


# ── 6. macro_composite_z ──────────────────────────────────────


@FactorRegistry.register("macro_composite_z", aliases=["MACRO_COMPOSITE_Z"])
class MacroCompositeZFactor(FactorBase):
    """macro_composite 的 z-score 版本。"""

    name = "macro_composite_z"
    category = "defense_composite"
    description = "宏观敏感度综合得分 z-score"
    min_history = 120

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        mc = MacroCompositeFactor(name="macro_composite", data_source=self.data_source).compute(
            symbol, end_date=end_date, **kwargs
        )
        if mc.empty or mc.notna().sum() < 5:
            return pd.Series(dtype=float)
        mean = mc.mean()
        std = mc.std()
        if std == 0 or np.isnan(std):
            return pd.Series(dtype=float, index=mc.index)
        return (mc - mean) / std


