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

import logging
import warnings

import numpy as np
import pandas as pd

from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── Panel-level batch computation ────────────────────────


def compute_composite_panels(input_panels: dict) -> dict[str, pd.DataFrame]:
    """综合防御得分: 质量 + 估值 + 低波 + 分红 (per-stock average)

    匹配 evaluate_defense_alpha_theme.add_defense_composite.
    纯函数，不从磁盘加载数据。
    """
    panels: dict[str, pd.DataFrame] = {}

    def _avg_rank(keys, invert=False):
        """Average per-stock percentile rank across multiple panels, ignoring NaN."""
        parts = []
        for k in keys:
            src = input_panels[k]
            if isinstance(src, pd.Series):
                src = src.to_frame()
            rk = src.rank(axis=1, pct=True)
            if invert:
                rk = -rk
            parts.append(rk)
        if not parts:
            return None
        ref = max(parts, key=lambda p: p.shape[0] * p.shape[1])
        aligned = [p.reindex(index=ref.index, columns=ref.columns) for p in parts]
        arr = np.stack([df.values for df in aligned], axis=-1)
        avg = np.nanmean(arr, axis=-1)
        return pd.DataFrame(avg, index=ref.index, columns=ref.columns)

    sub_means: list[pd.DataFrame] = []

    # 质量子得分
    q_cols = [k for k in ["defense_profitability", "defense_price_stability",
                           "defense_quality_raw", "defense_accrual_proxy"]
              if k in input_panels]
    if len(q_cols) >= 2:
        q_avg = _avg_rank(q_cols)
        if q_avg is not None:
            sub_means.append(q_avg)

    # 估值子得分
    v_cols = [k for k in ["value_earnings_yield", "value_book_to_price",
                           "value_ps_inv", "value_pcf_inv"]
              if k in input_panels]
    if len(v_cols) >= 2:
        v_avg = _avg_rank(v_cols)
        if v_avg is not None:
            sub_means.append(v_avg)

    # 低波子得分 (负volatility = 低波越好)
    lv_cols = [k for k in ["volatility_60", "volatility_20"] if k in input_panels]
    if len(lv_cols) >= 1:
        lv_avg = _avg_rank(lv_cols, invert=True)
        if lv_avg is not None:
            sub_means.append(lv_avg)

    # 分红子得分
    d_cols = [k for k in ["dividend_quality", "dividend_yield_ttm", "dividend_stability"]
              if k in input_panels]
    if len(d_cols) >= 1:
        d_avg = _avg_rank(d_cols)
        if d_avg is not None:
            sub_means.append(d_avg)

    if len(sub_means) >= 2:
        template = None
        for s in sub_means:
            if isinstance(s, pd.DataFrame):
                template = s
                break
        if template is not None:
            aligned = []
            for s in sub_means:
                if isinstance(s, pd.Series):
                    df = pd.DataFrame(
                        np.tile(s.values.reshape(-1, 1), (1, template.shape[1])),
                        index=template.index, columns=template.columns,
                    )
                    aligned.append(df)
                else:
                    aligned.append(s.reindex(index=template.index, columns=template.columns))
            arr = np.stack([df.values for df in aligned], axis=-1)
            avg = np.nanmean(arr, axis=-1)
            panels["defense_composite"] = pd.DataFrame(
                avg, index=template.index, columns=template.columns
            )

            # z-score version
            comp = panels["defense_composite"]
            c_mean = comp.mean(axis=1)
            c_std = comp.std(axis=1).replace(0, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                panels["defense_composite_z"] = comp.sub(c_mean, axis=0).div(c_std, axis=0)

    return panels


def compute_growth_panels(input_panels: dict) -> dict[str, pd.DataFrame]:
    """Build Growth Composite from yoy_* factors.

    匹配 evaluate_defense_alpha_theme.add_growth_composite.
    纯函数，不从磁盘加载数据。
    """
    panels: dict[str, pd.DataFrame] = {}
    yoy_cols = [k for k in input_panels if k.startswith("yoy_")]

    if len(yoy_cols) < 2:
        return panels

    yoy_ranked = pd.concat(
        [input_panels[k].rank(axis=1, pct=True) for k in yoy_cols],
        axis=1, keys=yoy_cols
    )
    panels["growth_composite"] = yoy_ranked.T.groupby(level=0).mean().T

    # z-score version
    gc = panels["growth_composite"]
    g_mean = gc.mean(axis=1)
    g_std = gc.std(axis=1).replace(0, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        panels["growth_composite_z"] = gc.sub(g_mean, axis=0).div(g_std, axis=0)

    return panels


def compute_macro_composite_panels(input_panels: dict) -> dict[str, pd.DataFrame]:
    """Build Macro Composite from macro sensitivity factors.

    匹配 evaluate_defense_alpha_theme.add_macro_composite.
    纯函数，不从磁盘加载数据。
    """
    panels: dict[str, pd.DataFrame] = {}

    macro_long = [k for k in input_panels if k.endswith("_defensive_composite")]
    macro_short = [k for k in input_panels if k.startswith("macro_rate_beta_") or
                   k.startswith("macro_spread_beta_") or
                   k.startswith("macro_shibor_beta_")]

    ranked_parts = []
    for k in macro_long:
        ranked_parts.append(input_panels[k].rank(axis=1, pct=True))
    for k in macro_short:
        ranked_parts.append(-input_panels[k].rank(axis=1, pct=True))

    if not ranked_parts:
        return panels

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        arr = np.stack([df.values for df in ranked_parts], axis=-1)
        avg = np.nanmean(arr, axis=-1)

    ref = ranked_parts[0]
    panels["macro_composite"] = pd.DataFrame(avg, index=ref.index, columns=ref.columns)

    # z-score version
    mc = panels["macro_composite"]
    m_mean = mc.mean(axis=1)
    m_std = mc.std(axis=1).replace(0, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        panels["macro_composite_z"] = mc.sub(m_mean, axis=0).div(m_std, axis=0)

    return panels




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
        """加载所有 yoy_* 因子并等权平均 (使用 FactorCache 替代目录扫描)."""
        count = kwargs.get("count") or 500
<<<<<<< Updated upstream
        end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        
        cache = FactorCache()
        yoy_factors = ["yoy_eps_q", "yoy_roe", "yoy_np_q", "yoy_orps", "yoy_ocfps"]
        panels = cache.get_many(yoy_factors, "2000-01-01", end, ffill_days=0, ohlcv_fallback=False, return_format="dict")
        if not panels:
            return pd.Series(dtype=float)
        
        sym = symbol.lower().strip()
        series_list = []
        for name, panel in panels.items():
            sym_cols = [c for c in panel.columns if c.lower().strip() == sym]
            if not sym_cols:
                continue
            s = panel[sym_cols[0]].dropna()
            if not s.empty:
                series_list.append(s)
        
        if not series_list:
            return pd.Series(dtype=float)
        
        result = pd.concat(series_list, axis=1).mean(axis=1)
        result = result.sort_index()
=======
        # Load yoy_* factors via FactorCache (replaces glob.glob + pd.read_parquet)
        from analysis_v2.core.factor_cache import FactorCache
        cache = FactorCache(str(FACTOR_CACHE_DIR))
        # Get all available yoy factors
        trial_yoy = ["yoy_eps", "yoy_roe", "yoy_np_q", "yoy_orps", "yoy_ocfps"]
        # Filter start date
        est_start = pd.Timestamp(end_date) - pd.Timedelta(days=count * 2) if end_date else "2018-01-01"
        factors = cache.get_many(trial_yoy, start_date=str(est_start.date()), end_date=end_date)
        if factors is None or factors.empty:
            return pd.Series(dtype=float)
        # MultiIndex columns: top level = factor name, bottom level = symbol
        if isinstance(factors.columns, pd.MultiIndex):
            # Get only columns for this symbol
            sym = symbol.lower().strip()
            avail = [c for c in factors.columns if isinstance(c, tuple) and c[1].lower() == sym]
            if not avail:
                return pd.Series(dtype=float)
            result = factors[avail].mean(axis=1)
        else:
            return pd.Series(dtype=float)
>>>>>>> Stashed changes
        if end_date is not None:
            result = result[result.index <= pd.Timestamp(end_date)]
        if count and len(result) > count:
            result = result.iloc[-count:]
        return result.astype(float)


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


