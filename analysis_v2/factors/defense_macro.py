"""
宏观因子 — 利率敏感 β、利差敏感 β、Shibor 敏感 β、防御复合分

来自 evaluate_defense_alpha_theme.py add_macro_factors:
  - macro_rate_beta_60/120      : cov(rets, Δrate) / var(Δrate)
  - macro_spread_beta_60/120    : cov(rets, Δspread) / var(Δspread)
  - macro_shibor_beta_60/120    : cov(rets, Δshibor) / var(Δshibor)
  - macro_defensive_composite   : 负均值(rate_beta_60, rate_beta_120)

依赖:
    data_cache/market_data/daily/{bond_yield,shibor_rate}/
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── Macro data cache


# ── Panel-level batch computation ────────────────────────


def compute_macro_panels(
    rets: pd.DataFrame,
    bond_yield: pd.DataFrame | None = None,
    shibor: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """计算宏观敏感度因子面板。

    匹配 evaluate_defense_alpha_theme.add_macro_factors.
    纯函数，不接受 cache_dir/start_date/end_date。
    """
    panels: dict[str, pd.DataFrame] = {}

    if bond_yield is None or bond_yield.empty:
        return panels

    common_dates = rets.index.intersection(bond_yield.index)
    if len(common_dates) < 5:
        if not isinstance(bond_yield.index, pd.DatetimeIndex):
            bond_yield.index = pd.to_datetime(bond_yield.index)
        common_dates = rets.index.intersection(bond_yield.index)

    if shibor is not None and len(shibor) >= 5:
        shibor_overlap = shibor.index.intersection(common_dates)
        if len(shibor_overlap) >= 5:
            common_dates = shibor_overlap

    if len(common_dates) < 20:
        return panels

    rets_a = rets.loc[common_dates]
    bond_a = bond_yield.loc[common_dates]
    shibor_a = shibor.reindex(common_dates) if shibor is not None else None

    if "yield_cn_10y" in bond_a.columns:
        d_rate = bond_a["yield_cn_10y"].diff()
    else:
        d_rate = bond_a.iloc[:, 0].diff() if len(bond_a.columns) > 0 else pd.Series(dtype=float)
    if "yield_cn_spread_10_2" in bond_a.columns:
        d_spread = bond_a["yield_cn_spread_10_2"].diff()
    else:
        d_spread = bond_a.iloc[:, 1].diff() if len(bond_a.columns) > 1 else pd.Series(dtype=float)
    d_shibor = shibor_a.iloc[:, 0].diff() if shibor_a is not None and len(shibor_a.columns) > 0 else pd.Series(dtype=float)

    for w in [60, 120]:
        var_rate = d_rate.rolling(w, min_periods=30).var()
        cov = rets_a.rolling(w, min_periods=30).cov(d_rate)
        beta_rate = cov.div(var_rate.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
        panels[f"macro_rate_beta_{w}"] = beta_rate.reindex(index=rets.index, columns=rets.columns)

        var_sp = d_spread.rolling(w, min_periods=30).var()
        cov_sp = rets_a.rolling(w, min_periods=30).cov(d_spread)
        beta_sp = cov_sp.div(var_sp.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
        panels[f"macro_spread_beta_{w}"] = beta_sp.reindex(index=rets.index, columns=rets.columns)

        if shibor_a is not None:
            var_sh = d_shibor.rolling(w, min_periods=30).var()
            cov_sh = rets_a.rolling(w, min_periods=30).cov(d_shibor)
            beta_sh = cov_sh.div(var_sh.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
            panels[f"macro_shibor_beta_{w}"] = beta_sh.reindex(index=rets.index, columns=rets.columns)

    rate_beta_keys = [k for k in panels if k.startswith("macro_rate_beta_")]
    if len(rate_beta_keys) >= 1:
        for k in rate_beta_keys:
            panels[f"{k}_defensive"] = (-panels[k].rank(axis=1, pct=True))
        def_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in rate_beta_keys],
            axis=1, keys=rate_beta_keys
        )
        panels["macro_defensive_composite"] = def_ranked.T.groupby(level=0).mean().T

    return panels


# ────────────────────────────────────────

_MACRO_CACHE: dict[str, pd.DataFrame] = {}


def _load_macro_panel(subdir: str, cols: list[str] | None = None) -> pd.DataFrame | None:
    """Load macro time series as dates × columns DataFrame, cached."""
    cache_key = f"{subdir}:{','.join(cols) if cols else 'all'}"
    if cache_key in _MACRO_CACHE:
        return _MACRO_CACHE[cache_key]

    base = pathlib.Path(FACTOR_CACHE_DIR.parent) / "market_data" / "daily" / subdir
    if not base.exists():
        return None

    dirs = sorted([d for d in base.glob("date=*")])
    if not dirs:
        return None

    # Read all parquet files into a single list of dicts
    rows: list[dict] = []
    for d in dirs:
        date_str = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    df = pd.read_parquet(fpath)
                    # Keep requested columns or all non-source columns
                    keep = [c for c in (cols or df.columns) if c in df.columns and c != "_source"]
                    if not keep:
                        break
                    row: dict = {"date": date_str}
                    for c in keep:
                        vals = df[c].dropna()
                        if len(vals) > 0:
                            row[c] = vals.iloc[0]
                    rows.append(row)
                except Exception:
                    pass
                break

    if not rows:
        return None

    result = pd.DataFrame(rows).set_index("date").sort_index()
    result.index = pd.to_datetime(result.index)
    result = result[~result.index.duplicated(keep="first")]
    _MACRO_CACHE[cache_key] = result
    return result


# ── Macro Beta Base ─────────────────────────────────────────


class _BaseMacroBetaFactor(FactorBase):
    """滚动 β 基类: cov(stock_rets, macro_change) / var(macro_change)."""

    window: int = 60
    min_periods: int = 30
    macro_subdir: str = "bond_yield"
    macro_col: str = "yield_cn_10y"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max((count or 250) + self.window + 30, 500)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        rets = df["close"].pct_change()

        macro_panel = _load_macro_panel(self.macro_subdir, [self.macro_col])
        if macro_panel is None or self.macro_col not in macro_panel.columns:
            return pd.Series(dtype=float)

        macro_ts = macro_panel[self.macro_col].dropna()
        macro_change = macro_ts.diff()

        # 对齐日期
        common_dates = rets.index.intersection(macro_change.index)
        if len(common_dates) < self.min_periods:
            return pd.Series(dtype=float)

        rets_a = rets.reindex(common_dates)
        macro_a = macro_change.reindex(common_dates)

        var_m = macro_a.rolling(self.window, min_periods=self.min_periods).var()
        cov = rets_a.rolling(self.window, min_periods=self.min_periods).cov(macro_a)

        beta = cov.div(var_m.replace(0, float("nan")).values).replace(
            [float("inf"), float("-inf")], float("nan")
        )
        return _trim_result(beta.reindex(rets.index), count)


# ── Rate Beta — 利率敏感 β ──────────────────────────────────


@FactorRegistry.register("macro_rate_beta_60", aliases=["MACRO_RATE_BETA_60"])
class MacroRateBeta60Factor(_BaseMacroBetaFactor):
    """利率敏感 β — 60 日滚动窗口."""
    name = "macro_rate_beta_60"
    category = "defense_macro"
    description = "宏观 — 利率敏感 β (60日)"
    window = 60


@FactorRegistry.register("macro_rate_beta_120", aliases=["MACRO_RATE_BETA_120"])
class MacroRateBeta120Factor(_BaseMacroBetaFactor):
    """利率敏感 β — 120 日滚动窗口."""
    name = "macro_rate_beta_120"
    category = "defense_macro"
    description = "宏观 — 利率敏感 β (120日)"
    window = 120


# ── Spread Beta — 利差敏感 β ────────────────────────────────


class _BaseSpreadBetaFactor(_BaseMacroBetaFactor):
    macro_col = "yield_cn_spread_10_2"


@FactorRegistry.register("macro_spread_beta_60", aliases=["MACRO_SPREAD_BETA_60"])
class MacroSpreadBeta60Factor(_BaseSpreadBetaFactor):
    """利差敏感 β — 60 日滚动窗口."""
    name = "macro_spread_beta_60"
    category = "defense_macro"
    description = "宏观 — 利差敏感 β (60日)"
    window = 60


@FactorRegistry.register("macro_spread_beta_120", aliases=["MACRO_SPREAD_BETA_120"])
class MacroSpreadBeta120Factor(_BaseSpreadBetaFactor):
    """利差敏感 β — 120 日滚动窗口."""
    name = "macro_spread_beta_120"
    category = "defense_macro"
    description = "宏观 — 利差敏感 β (120日)"
    window = 120


# ── Shibor Beta — Shibor 敏感 β ─────────────────────────────


class _BaseShiborBetaFactor(_BaseMacroBetaFactor):
    macro_subdir = "shibor_rate"
    macro_col = "shibor_3m"


@FactorRegistry.register("macro_shibor_beta_60", aliases=["MACRO_SHIBOR_BETA_60"])
class MacroShiborBeta60Factor(_BaseShiborBetaFactor):
    """Shibor 敏感 β — 60 日滚动窗口."""
    name = "macro_shibor_beta_60"
    category = "defense_macro"
    description = "宏观 — Shibor 敏感 β (60日)"
    window = 60


@FactorRegistry.register("macro_shibor_beta_120", aliases=["MACRO_SHIBOR_BETA_120"])
class MacroShiborBeta120Factor(_BaseShiborBetaFactor):
    """Shibor 敏感 β — 120 日滚动窗口."""
    name = "macro_shibor_beta_120"
    category = "defense_macro"
    description = "宏观 — Shibor 敏感 β (120日)"
    window = 120


# ── Defensive Composite — 防御复合分 ────────────────────────


@FactorRegistry.register(
    "macro_defensive_composite", aliases=["MACRO_DEFENSIVE_COMPOSITE"]
)
class MacroDefensiveCompositeFactor(FactorBase):
    """宏观防御复合分: 负平均利率敏感度.

    评估管线中:
        macro_defensive_composite = mean(rank(-rate_beta_60), rank(-rate_beta_120))
    由于 cross-sectional rank 无法在单票 compute 中计算，这里简化为:
        macro_defensive_composite = -(rate_beta_60 + rate_beta_120) / 2
    方向保持一致 (负值 = 防御性更强).
    """

    name = "macro_defensive_composite"
    category = "defense_macro"
    description = "宏观 — 防御复合分（负平均利率 β）"
    min_history = 180

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        beta_60 = MacroRateBeta60Factor(data_source=self.data_source).compute(
            symbol, end_date=end_date, count=count
        )
        beta_120 = MacroRateBeta120Factor(data_source=self.data_source).compute(
            symbol, end_date=end_date, count=count
        )
        if beta_60.empty and beta_120.empty:
            return pd.Series(dtype=float)
        if beta_60.empty:
            return _trim_result(-beta_120, count)
        if beta_120.empty:
            return _trim_result(-beta_60, count)
        combined = pd.concat({"b60": beta_60, "b120": beta_120}, axis=1)
        composite = -(combined["b60"].fillna(0) + combined["b120"].fillna(0)) / 2
        return _trim_result(composite, count)


# ── Panel-level batch computation ────────────────────────


def compute_macro_panels(
    rets: pd.DataFrame,
    bond_yield: pd.DataFrame | None = None,
    shibor: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """计算宏观敏感度因子面板。

    匹配 evaluate_defense_alpha_theme.add_macro_factors.
    纯函数，不接受 cache_dir/start_date/end_date。
    """
    panels: dict[str, pd.DataFrame] = {}

    if bond_yield is None or bond_yield.empty:
        return panels

    common_dates = rets.index.intersection(bond_yield.index)
    if len(common_dates) < 5:
        if not isinstance(bond_yield.index, pd.DatetimeIndex):
            bond_yield.index = pd.to_datetime(bond_yield.index)
        common_dates = rets.index.intersection(bond_yield.index)

    if shibor is not None and len(shibor) >= 5:
        shibor_overlap = shibor.index.intersection(common_dates)
        if len(shibor_overlap) >= 5:
            common_dates = shibor_overlap

    if len(common_dates) < 20:
        return panels

    rets_a = rets.loc[common_dates]
    bond_a = bond_yield.loc[common_dates]
    shibor_a = shibor.reindex(common_dates) if shibor is not None else None

    if "yield_cn_10y" in bond_a.columns:
        d_rate = bond_a["yield_cn_10y"].diff()
    else:
        d_rate = bond_a.iloc[:, 0].diff() if len(bond_a.columns) > 0 else pd.Series(dtype=float)
    if "yield_cn_spread_10_2" in bond_a.columns:
        d_spread = bond_a["yield_cn_spread_10_2"].diff()
    else:
        d_spread = bond_a.iloc[:, 1].diff() if len(bond_a.columns) > 1 else pd.Series(dtype=float)
    d_shibor = shibor_a.iloc[:, 0].diff() if shibor_a is not None and len(shibor_a.columns) > 0 else pd.Series(dtype=float)

    for w in [60, 120]:
        var_rate = d_rate.rolling(w, min_periods=30).var()
        cov = rets_a.rolling(w, min_periods=30).cov(d_rate)
        beta_rate = cov.div(var_rate.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
        panels[f"macro_rate_beta_{w}"] = beta_rate.reindex(index=rets.index, columns=rets.columns)

        var_sp = d_spread.rolling(w, min_periods=30).var()
        cov_sp = rets_a.rolling(w, min_periods=30).cov(d_spread)
        beta_sp = cov_sp.div(var_sp.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
        panels[f"macro_spread_beta_{w}"] = beta_sp.reindex(index=rets.index, columns=rets.columns)

        if shibor_a is not None:
            var_sh = d_shibor.rolling(w, min_periods=30).var()
            cov_sh = rets_a.rolling(w, min_periods=30).cov(d_shibor)
            beta_sh = cov_sh.div(var_sh.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
            panels[f"macro_shibor_beta_{w}"] = beta_sh.reindex(index=rets.index, columns=rets.columns)

    rate_beta_keys = [k for k in panels if k.startswith("macro_rate_beta_")]
    if len(rate_beta_keys) >= 1:
        for k in rate_beta_keys:
            panels[f"{k}_defensive"] = (-panels[k].rank(axis=1, pct=True))
        def_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in rate_beta_keys],
            axis=1, keys=rate_beta_keys
        )
        panels["macro_defensive_composite"] = def_ranked.T.groupby(level=0).mean().T

    return panels


