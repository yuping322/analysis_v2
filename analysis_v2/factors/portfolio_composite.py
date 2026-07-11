"""
组合因子 — 四支柱复合得分（4 个）v2
import pyarrow.parquet as pq

将多个子因子通过 z-score 等权合成为单一复合得分。
v2 修复: SUB_FACTORS 改用实际 cache 中的列名

数据来源: data_cache/factors/2026/2026-05-29/ 中的 15 个 parquet 文件
- factors_risk_factors: sharpe_ratio_60, variance_60/20/120
- factors_raw: raw_valuation_pe_ratio_lag0, raw_valuation_pb_ratio_lag0,
                raw_valuation_market_cap_lag0, raw_money_flow_net_inflow_lag0
- factors_momentum: price_1m, price_3m, price_1y, trix_10, bbic, plrc_6
- factors_sentiment: psy, vr, ar, br
- factors_volume: cmf_20, force_index, obv_slope
- factors_technical: close_location_value, body_ratio
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _robust_zscore(s: pd.Series) -> pd.Series:
    """MAD-based robust z-score with 5-MAD cap"""
    s = s.astype(float)
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or (isinstance(mad, float) and np.isnan(mad)):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - 5 * mad, med + 5 * mad) if mad > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)


def _read_factor_values(date_str: str, col_name: str, cache_dir: str) -> pd.Series | None:
    base = Path(cache_dir)
    date_dir = None
    for yr in sorted(base.glob("*"), reverse=True):
        if yr.is_dir() and yr.name.isdigit() and len(yr.name) == 4:
            d = yr / date_str
            if d.exists():
                date_dir = d
                break
    if date_dir is None:
        return None
    for fp in sorted(date_dir.glob("factors_*.parquet")):
        try:
            import pyarrow.parquet as pq; cols = pq.read_schema(fp).names
            target_col = None
            if col_name in cols:
                target_col = col_name
            else:
                for c in cols:
                    if c.lower() == col_name.lower():
                        target_col = c
                        break
            if target_col is None:
                continue
            read_cols = [target_col, "symbol"] if target_col != "symbol" else ["symbol"]
            df = pd.read_parquet(fp, columns=read_cols)
            ser = df.set_index("symbol")[target_col]
            return ser.replace([np.inf, -np.inf], np.nan)
        except Exception:
            continue
    return None


def _read_date_panel(date_str: str, cache_dir: str, factor_names: list[str]) -> pd.DataFrame:
    rows = []
    for fn in factor_names:
        ser = _read_factor_values(date_str, fn, cache_dir)
        if ser is not None and not ser.empty:
            rows.append(ser.to_frame(fn))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, axis=1)


def _normalize_and_composite(df: pd.DataFrame, reverse_cols: list[str] | None = None) -> pd.Series:
    if df.empty or df.shape[1] == 0:
        return pd.Series(dtype=float)
    reverse_cols = reverse_cols or []
    zs = {}
    for col in df.columns:
        ser = _robust_zscore(df[col].dropna())
        if col in reverse_cols:
            ser = -ser if isinstance(ser, pd.Series) else ser
        zs[col] = ser
    comp = pd.concat(zs.values(), axis=1).mean(axis=1, skipna=True)
    nv = pd.concat(zs.values(), axis=1).notna().sum(axis=1)
    comp = comp.where(nv > 0, np.nan)
    return comp.rank(pct=True)


def _resolve_dates(cache_dir: str, start: str | None, end: str | None) -> list[str]:
    base = Path(cache_dir)
    found: set[str] = set()
    for yr in sorted(base.glob("*"), reverse=True):
        if yr.is_dir() and yr.name.isdigit() and len(yr.name) == 4:
            for d in sorted(yr.glob("*")):
                if d.is_dir() and any(f.name.startswith("factors_") for f in d.glob("*.parquet")):
                    if start and d.name < start: continue
                    if end and d.name > end: continue
                    found.add(d.name)
    return sorted(found)


def _composite_batch(
    symbols: list[str], end_date: str | None, start_date: str | None,
    cache_dir: str, factor_names: list[str], reverse_cols: list[str],
) -> pd.DataFrame:
    dates = _resolve_dates(cache_dir, start_date, end_date)
    if not dates:
        return pd.DataFrame()
    if not start_date and end_date:
        dates = [d for d in dates if d <= end_date]
        if len(dates) > 5:
            dates = dates[-5:]
    results = []
    for dt in dates:
        panel = _read_date_panel(dt, cache_dir, factor_names)
        if panel.empty:
            continue
        sc = _normalize_and_composite(panel, reverse_cols)
        if sc.empty:
            continue
        row = sc.to_frame(dt).T
        row.index.name = "date"
        results.append(row)
    if not results:
        return pd.DataFrame()
    return pd.concat(results).replace([np.inf, -np.inf], np.nan)


def _make_compute(cls_instance, sub_factors: list[tuple[str, bool]]):
    """Factory for the compute method — captures sub_factors in closure."""
    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        syms = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(syms, end_date=end_date, start_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)
    return compute


# ── defense_score ────────────────────────────────────────────────

@FactorRegistry.register("defense_score", aliases=["防御得分", "DEFENSE", "defense"])
class DefenseScoreFactor(FactorBase):
    """防御综合得分: Quality(sharpe_ratio_60) + Value(inverse PE/PB) + LowVol(inverse variance_60/20)"""
    name = "defense_score"
    category = "portfolio_composite"
    description = "防御综合得分: quality + value + low_vol + dividend 等权合成"
    detail = ("子因子: sharpe_ratio_60(Q), gs_sharpe_ratio(Q), "
              "raw_valuation_pe_ratio_lag0(V,inv), raw_valuation_pb_ratio_lag0(V,inv), "
              "variance_60(LV,inv), variance_20(LV,inv), gs_sortino_ratio(Q)")
    min_history = 1
    SUB_FACTORS = [
        ("sharpe_ratio_60", False),              # quality (risk-adjusted return)
        ("gs_sharpe_ratio", False),              # quality alt
        ("raw_valuation_pe_ratio_lag0", True),   # value (lower PE=cheaper)
        ("raw_valuation_pb_ratio_lag0", True),   # value (lower PB=cheaper)
        ("variance_60", True),                   # low vol (lower variance=stable)
        ("variance_20", True),                   # low vol
        ("gs_sortino_ratio", False),             # quality (downside-adjusted)
    ]

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        syms = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(syms, end_date=end_date, start_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(self, symbols, end_date=None, start_date=None, **kw):
        from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
        cd = str(FACTOR_CACHE_DIR)
        fn = [t[0] for t in self.SUB_FACTORS]
        rc = [t[0] for t in self.SUB_FACTORS if t[1]]
        return _composite_batch(symbols, end_date, start_date, cd, fn, rc)


# ── alpha_composite_score ────────────────────────────────────────

@FactorRegistry.register("alpha_composite_score", aliases=["进攻得分", "ALPHA"])
class AlphaCompositeFactor(FactorBase):
    name = "alpha_composite_score"
    category = "portfolio_composite"
    description = "进攻综合得分: momentum + money_flow 等权合成"
    detail = "子因子: price_1m, price_3m, trix_10, raw_money_flow_net_inflow_lag0, bbic, plrc_6"
    min_history = 1
    SUB_FACTORS = [
        ("price_1m", False),                        # price momentum
        ("price_3m", False),                        # medium-term momentum
        ("trix_10", False),                         # triple smoothed EMA momentum
        ("raw_money_flow_net_inflow_lag0", False),  # money flow
        ("bbic", False),                            # bull/bear indicator
        ("plrc_6", False),                          # price rank correlation
    ]

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        syms = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(syms, end_date=end_date, start_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(self, symbols, end_date=None, start_date=None, **kw):
        from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
        cd = str(FACTOR_CACHE_DIR)
        fn = [t[0] for t in self.SUB_FACTORS]
        rc = [t[0] for t in self.SUB_FACTORS if t[1]]
        return _composite_batch(symbols, end_date, start_date, cd, fn, rc)


# ── theme_temp_composite ─────────────────────────────────────────

@FactorRegistry.register("theme_temp_composite", aliases=["题材得分", "THEME"])
class ThemeTempCompositeFactor(FactorBase):
    name = "theme_temp_composite"
    category = "portfolio_composite"
    description = "短线题材综合得分: sentiment + money_flow + candlestick 等权合成"
    detail = "子因子: PSY, VR, AR, BR, CMF_20, close_location_value, body_ratio"
    min_history = 1
    SUB_FACTORS = [
        ("psy", False),               # sentiment indicator
        ("vr", False),                # volume ratio sentiment
        ("ar", False),                # AR sentiment
        ("br", False),                # BR sentiment
        ("cmf_20", False),            # Chaikin Money Flow
        ("close_location_value", False),  # candlestick close position
        ("body_ratio", False),        # candlestick body ratio
    ]

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        syms = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(syms, end_date=end_date, start_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(self, symbols, end_date=None, start_date=None, **kw):
        from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
        cd = str(FACTOR_CACHE_DIR)
        fn = [t[0] for t in self.SUB_FACTORS]
        rc = [t[0] for t in self.SUB_FACTORS if t[1]]
        return _composite_batch(symbols, end_date, start_date, cd, fn, rc)


# ── smb_composite_score ──────────────────────────────────────────

@FactorRegistry.register("smb_composite_score", aliases=["小盘得分", "SMB"])
class SmbCompositeScoreFactor(FactorBase):
    name = "smb_composite_score"
    category = "portfolio_composite"
    description = "小盘暴露得分: -size(ln_market_cap) → rank(pct)"
    detail = "子因子: raw_valuation_market_cap_lag0 (inverse: 市值越小得分越高)"
    min_history = 1
    SUB_FACTORS = [("raw_valuation_market_cap_lag0", True)]

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        syms = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(syms, end_date=end_date, start_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(self, symbols, end_date=None, start_date=None, **kw):
        from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
        cd = str(FACTOR_CACHE_DIR)
        fn = [t[0] for t in self.SUB_FACTORS]
        rc = [t[0] for t in self.SUB_FACTORS if t[1]]
        return _composite_batch(symbols, end_date, start_date, cd, fn, rc)

# ── end of portfolio_composite.py ──────────────────────────────────────────
# ── growth_composite_score ────────────────────────────────────────

@FactorRegistry.register("growth_composite_score", aliases=["成长得分", "GROWTH"])
class GrowthCompositeScoreFactor(FactorBase):
    """成长综合得分: EPS成长 + ROE + 净利润增速 + 营收增速 + 经营现金流增速 等权合成"""
    name = "growth_composite_score"
    category = "portfolio_composite"
    description = "成长综合得分: yoy_eps + yoy_roe + yoy_np_q + yoy_orps + yoy_ocfps 等权合成"
    detail = ("子因子: yoy_eps(EPS成长), yoy_roe(ROE), yoy_np_q(净利润增速), "
              "yoy_orps(营收增速), yoy_ocfps(经营现金流增速)")
    min_history = 1
    SUB_FACTORS = [
        ("yoy_eps", False),       # EPS YoY growth
        ("yoy_roe", False),       # ROE YoY change
        ("yoy_np_q", False),      # Net profit YoY growth (quarterly)
        ("yoy_orps", False),      # Operating revenue per share YoY growth
        ("yoy_ocfps", False),     # Operating cash flow per share YoY growth
    ]

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        syms = ds.list_symbols() if ds and hasattr(ds, "list_symbols") else [symbol]
        df = self.compute_batch(syms, end_date=end_date, start_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        ser.index = pd.to_datetime(ser.index)
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(self, symbols, end_date=None, start_date=None, **kw):
        from ..core import FactorCache
from ..core.config import FACTOR_CACHE_DIR
        cd = str(FACTOR_CACHE_DIR)
        fn = [t[0] for t in self.SUB_FACTORS]
        rc = [t[0] for t in self.SUB_FACTORS if t[1]]
        return _composite_batch(symbols, end_date, start_date, cd, fn, rc)
