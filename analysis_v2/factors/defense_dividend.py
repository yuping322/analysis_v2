"""
分红因子 — 来自 evaluate_defense_alpha_theme.py add_defense_quality + add_dividend_factors

因子:
    - dividend_yield_ttm: TTM 股息率
    - dividend_yield_trailing: 滚动股息率
    - dividend_stability: 分红稳定性 (-CV 20d)
    - dividend_growth_ttm: 股息增长率
    - dividend_score: 分红得分（股息率排名 + 稳定性排名）
    - dividend_quality: 分红质量（稳定性+增长+收益率）

依赖:
    - dv_ttm, dv_ratio 数据从 stock_valuation 加载
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR, WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_VALUATION_DIR = FACTOR_CACHE_DIR.parent / "market_data" / "daily" / "stock_valuation"


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.div(b.replace(0, np.nan))


def _load_val_series(
    symbol: str,
    col: str,
    end_date: str | None = None,
    count: int = 500,
) -> pd.Series | None:
    """从 stock_valuation 加载单列序列。"""
    from pathlib import Path
    base = Path(_VALUATION_DIR)
    if not base.exists():
        return None
    dirs = sorted([d for d in base.glob("date=*")])
    if end_date:
        dirs = [d for d in dirs if d.name.split("=")[1] <= end_date]
    dirs = dirs[-count:] if len(dirs) > count else dirs
    if not dirs:
        return None
    rows = []
    sym = symbol.lower().strip()
    for d in dirs:
        date_str = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    df = pd.read_parquet(fpath, columns=["symbol", col])
                    sub = df[df["symbol"].str.lower().str.strip() == sym]
                    if not sub.empty:
                        rows.append({"date": date_str, col: sub.iloc[0][col]})
                except Exception:
                    pass
                break
    if not rows:
        return None
    result = pd.DataFrame(rows).set_index("date").sort_index()[col]
    result.index = pd.to_datetime(result.index)
    return result


# ── Panel-level batch computation ────────────────────────


def compute_dividend_panels(
    dv_ttm: pd.DataFrame | None = None,
    dv_ratio: pd.DataFrame | None = None,
    rets: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """计算分红因子面板 — 匹配 evaluate_defense_alpha_theme.add_dividend_factors。

    产生 3 个面板: dividend_stability, dividend_growth_ttm, dividend_quality.
    dividend_yield_ttm 等面板由 compute_quality_panels 输出。
    """
    panels: dict[str, pd.DataFrame] = {}

    if dv_ttm is not None and not dv_ttm.empty:
        # 分红稳定性: ffill 后 rolling(20) CV, 取负号 (from add_dividend_factors)
        dv_ff = dv_ttm.ffill()
        dv_mean = dv_ff.rolling(20, min_periods=3).mean()
        dv_std = dv_ff.rolling(20, min_periods=3).std()
        panels["dividend_stability"] = -_safe_div(dv_std, dv_mean)

        # 股息增长率: pct_change 后 ffill 到每日 (from add_dividend_factors)
        if rets is not None and not rets.empty:
            dv_growth = dv_ttm.pct_change(fill_method=None)
            panels["dividend_growth_ttm"] = (
                dv_growth.reindex(index=rets.index, columns=rets.columns).ffill()
            )

        # 分红质量: stability rank + growth rank (取负) 的平均 (from add_dividend_factors)
        div_cols = [
            k for k in ["dividend_stability", "dividend_growth_ttm"]
            if k in panels
        ]
        if len(div_cols) >= 2:
            div_ranks = []
            for k in div_cols:
                src = panels[k]
                if isinstance(src, pd.Series):
                    src = src.to_frame()
                rk = src.rank(axis=1, pct=True)
                if k == "dividend_growth_ttm":
                    rk = -rk
                div_ranks.append(rk)
            import numpy as np
            arr = np.stack([df.values for df in div_ranks], axis=-1)
            quality = np.nanmean(arr, axis=-1)
            panels["dividend_quality"] = pd.DataFrame(
                quality, index=div_ranks[0].index, columns=div_ranks[0].columns
            )

    return panels


class DividendBatch:
    """Batch computation wrapper for dividend panels."""
    _compute_panels = staticmethod(compute_dividend_panels)



# ── 1. dividend_yield_ttm ──────────────────────────────────────


@FactorRegistry.register("dividend_yield_ttm", aliases=["DIVIDEND_YIELD_TTM", "dv_ttm"])
class DividendYieldTtmFactor(FactorBase):
    """TTM 股息率 (dv_ttm)。"""

    name = "dividend_yield_ttm"
    category = "defense_dividend"
    description = "TTM 股息率"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        dv = _load_val_series(symbol, "dv_ttm", end_date=end_date, count=count or 250)
        if dv is None or dv.empty:
            return pd.Series(dtype=float)
        return _trim_result(dv, count)


# ── 2. dividend_yield_trailing ─────────────────────────────────


@FactorRegistry.register("dividend_yield_trailing", aliases=["DIVIDEND_YIELD_TRAILING"])
class DividendYieldTrailingFactor(FactorBase):
    """滚动股息率 (dv_ratio)。"""

    name = "dividend_yield_trailing"
    category = "defense_dividend"
    description = "滚动股息率"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        dv = _load_val_series(symbol, "dv_ratio", end_date=end_date, count=count or 250)
        if dv is None or dv.empty:
            return pd.Series(dtype=float)
        return _trim_result(dv, count)


# ── 3. dividend_stability ─────────────────────────────────────


@FactorRegistry.register("dividend_stability", aliases=["DIVIDEND_STABILITY"])
class DividendStabilityFactor(FactorBase):
    """分红稳定性 — -CV(20 日 dv_ttm)，负号使得越稳定值越高。"""

    name = "dividend_stability"
    category = "defense_dividend"
    description = "分红稳定性 — -CV(dv_ttm, 20d)"
    min_history = 40

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        dv = _load_val_series(symbol, "dv_ttm", end_date=end_date, count=count or 250)
        if dv is None or dv.empty:
            return pd.Series(dtype=float)
        dv_mean = dv.rolling(20, min_periods=3).mean()
        dv_std = dv.rolling(20, min_periods=3).std()
        cv = _safe_div(dv_std, dv_mean)
        result = -cv
        return _trim_result(result, count)


# ── 4. dividend_growth_ttm ────────────────────────────────────


@FactorRegistry.register("dividend_growth_ttm", aliases=["DIVIDEND_GROWTH_TTM"])
class DividendGrowthTtmFactor(FactorBase):
    """股息增长率 — dv_ttm 的 pct_change。"""

    name = "dividend_growth_ttm"
    category = "defense_dividend"
    description = "股息增长率 — dv_ttm.pct_change()"
    min_history = 40

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        dv = _load_val_series(symbol, "dv_ttm", end_date=end_date, count=count or 250)
        if dv is None or dv.empty:
            return pd.Series(dtype=float)
        result = dv.pct_change(fill_method=None)
        return _trim_result(result, count)


# ── 5. dividend_score ─────────────────────────────────────────


@FactorRegistry.register("dividend_score", aliases=["DIVIDEND_SCORE"])
class DividendScoreFactor(FactorBase):
    """分红得分 — 股息率排名 + 稳定性排名的等权平均。

    只有单支股票时做时间序列 rank 近似，全面板时用 compute_batch 的截面 rank。
    """

    name = "dividend_score"
    category = "defense_dividend"
    description = "分红得分 — 股息率+稳定性 等权合成"
    min_history = 40

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count") or 250
        # 匹配 add_defense_quality: dividend_score = rank(dv_ttm) + rank(stability) 等权平均
        dv_ttm = _load_val_series(symbol, "dv_ttm", end_date=end_date, count=count)
        if dv_ttm is None or dv_ttm.empty:
            return pd.Series(dtype=float)
        # 分红稳定性 = -CV(20)
        dv_mean = dv_ttm.rolling(20, min_periods=3).mean()
        dv_std = dv_ttm.rolling(20, min_periods=3).std()
        stability = -_safe_div(dv_std, dv_mean)
        # 股息率 + 稳定性 rank 平均
        parts = [dv_ttm.rank(pct=True), stability.rank(pct=True)]
        combined = pd.concat(parts, axis=1).mean(axis=1)
        return _trim_result(combined, count)


# ── 6. dividend_quality ───────────────────────────────────────


@FactorRegistry.register("dividend_quality", aliases=["DIVIDEND_QUALITY"])
class DividendQualityFactor(FactorBase):
    """分红质量 — 稳定性+增长+收益率的等权综合。"""

    name = "dividend_quality"
    category = "defense_dividend"
    description = "分红质量 — 稳定性+增长+收益率 等权合成"
    min_history = 40

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count") or 250
        dv_ttm = _load_val_series(symbol, "dv_ttm", end_date=end_date, count=count)
        if dv_ttm is None or dv_ttm.empty:
            return pd.Series(dtype=float)
        # 分红稳定性 = -CV(20)
        stability = -_safe_div(
            dv_ttm.rolling(20, min_periods=3).std(),
            dv_ttm.rolling(20, min_periods=3).mean(),
        )
        # 股息增长率
        growth = dv_ttm.pct_change(fill_method=None)
        # 匹配 add_dividend_factors: growth rank 取负号
        result = pd.concat(
            [dv_ttm.rank(pct=True), stability.rank(pct=True), -growth.rank(pct=True)],
            axis=1,
        ).mean(axis=1)
        return _trim_result(result, count)


