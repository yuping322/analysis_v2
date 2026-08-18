"""
Strategy A novel factors — ported from strategy_b/compute_factors.py.

Factors (all cross-sectional ranking based):
  - corr_c10_amt20: price-volume decorrelation + amount stability
  - val_pb_amt_corr: low PB + amount stability + price-volume decorrelation
  - xa_qvix500_mom10_amt_corr: cross-asset risk × momentum + amount stable + price-vol decorr
  - val_pb_corr_only: low PB + price-volume decorrelation
  - corr_c10_only: price-volume decorrelation (pure)
  - corr_c10_vol60: price-volume decorrelation + volume stability
  - llr_low_corr_amt: low price level + price-vol decorrelation + amount stability
  - v34a_simple: composite of narrow range + low price + price-vol decorr + size + turnover + outflow
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core import FactorCache
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_panel(
    subdir: str,
    start_ymd: str = "2024-01-01",
    end_ymd: str = "2026-06-30",
    value_col: str = "close",
) -> pd.DataFrame:
    """Load a date×symbol panel via FactorCache."""
    cache = FactorCache()
    if subdir == "stock_daily":
        panels = cache.load_market_panel(start_ymd, end_ymd, columns=[value_col])
        panel = panels.get(value_col, pd.DataFrame())
        if not panel.empty:
            panel = (
                panel.apply(pd.to_numeric, errors="coerce").sort_index().astype(float)
            )
            panel.columns = panel.columns.str.lower()
        return panel
    per_date = cache.load_meta_panel(subdir, start_ymd, end_ymd, ignore_partition=True)
    if not isinstance(per_date, dict) or not per_date:
        return pd.DataFrame()
    rows = []
    for _dstr, df in per_date.items():
        if df is None or df.empty or value_col not in df.columns:
            continue
        keep = ["symbol", value_col]
        rows.append(df[keep].copy())
    if not rows:
        return pd.DataFrame()
    all_df = pd.concat(rows, ignore_index=True)
    if "date" not in all_df.columns:
        all_df["date"] = pd.NaT
    panel = all_df.pivot_table(
        index="date", columns="symbol", values=value_col, aggfunc="first"
    )
    panel = panel.sort_index().astype(float)
    panel.columns = panel.columns.str.lower()
    return panel


def _load_index_series(
    start_ymd: str = "2024-01-01",
    end_ymd: str = "2026-06-30",
    index_code: str = "000905.SH",
) -> pd.Series:
    """Load index daily close series via FactorCache."""
    cache = FactorCache()
    per_date = cache.load_meta_panel(
        "index_daily", start_ymd, end_ymd, ignore_partition=True
    )
    if not isinstance(per_date, dict) or not per_date:
        return pd.Series(dtype=float)
    rows = []
    for _dstr, df in per_date.items():
        if df is None or df.empty:
            continue
        if "index_code" not in df.columns or "close" not in df.columns:
            continue
        rows.append(df[["index_code", "close"]].copy())
    if not rows:
        return pd.Series(dtype=float)
    all_idx = pd.concat(rows, ignore_index=True)
    target = index_code.lower()
    match = all_idx[all_idx["index_code"].str.lower() == target]
    if match.empty:
        return pd.Series(dtype=float)
    close = match["close"]
    if not isinstance(close.index, pd.DatetimeIndex):
        close.index = pd.to_datetime(close.index)
    return close.sort_index()


def _load_industry_map() -> dict:
    """Load symbol → industry_code mapping via FactorCache snapshot."""
    cache = FactorCache()
    meta = cache.load_meta_panel("industry")
    if not isinstance(meta, pd.DataFrame) or meta.empty:
        return {}
    meta = meta.copy()
    if "symbol" not in meta.columns:
        return {}
    meta["symbol"] = meta["symbol"].astype(str).str.lower()
    meta["industry_l2"] = (
        meta.get("industry_l2", meta.get("industry_code", "OTHER"))
        .fillna("OTHER")
        .astype(str)
    )
    return dict(zip(meta["symbol"], meta["industry_l2"], strict=False))


def _cross_zscore(fp: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score."""
    return fp.subtract(fp.mean(axis=1), axis=0).div(
        fp.std(axis=1).replace(0, np.nan), axis=0
    )


def _cross_rank(fp: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank."""
    return fp.rank(axis=1, pct=True, na_option="keep")


def _negate(fp: pd.DataFrame) -> pd.DataFrame:
    return -fp


def _ind_neutralize(factor: pd.DataFrame, ind_map: dict) -> pd.DataFrame:
    """Cross-sectional industry neutralization via OLS."""
    result = factor.copy() * np.nan
    for date, row in factor.iterrows():
        valid = row.dropna()
        if len(valid) < 50:
            result.loc[date] = row
            continue
        symbols = valid.index
        ind_codes = [ind_map.get(s, "OTHER") for s in symbols]
        unique_inds = sorted(set(ind_codes))
        if len(unique_inds) <= 1:
            result.loc[date, symbols] = valid.values
            continue
        Y = valid.values
        dummies = pd.get_dummies(ind_codes).drop(
            columns=[unique_inds[0]], errors="ignore"
        )
        X = dummies.values.astype(float)
        try:
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            resid = Y - X @ beta
            result.loc[date, symbols] = resid
        except np.linalg.LinAlgError:
            result.loc[date, symbols] = valid.values
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 1. corr_c10_amt20
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("corr_c10_amt20", aliases=["CORR_C10_AMT20"])
class CorrC10Amt20Factor(FactorBase):
    """价量稳定 + 成交额稳定 — 第一优先核心因子。

    Formula: -rank(z(ts_corr_10d)) + -rank(z(std(log(amt+1), 20d)))
    """

    name = "corr_c10_amt20"
    category = "strategy_a_novel"
    description = "价量稳定+成交额稳定"
    min_history = 25

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        amount = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="amount"
        )
        if close.empty or volume.empty or amount.empty:
            return pd.DataFrame()
        ts_corr = close.T.rolling(10).corr(volume.T).T
        ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
        val = _cross_zscore(_negate(ts_corr)) + _cross_zscore(_negate(ts_amt_std))
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 2. val_pb_amt_corr
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("val_pb_amt_corr", aliases=["VAL_PB_AMT_CORR"])
class ValPbAmtCorrFactor(FactorBase):
    """价值稳定 — 低PB + 成交额稳定 + 价量稳定。

    Formula: z(-pb) + z(-amt_std_20) + z(-ts_corr_10)
    """

    name = "val_pb_amt_corr"
    category = "strategy_a_novel"
    description = "低PB+成交额稳定+价量稳定"
    min_history = 25

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        amount = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="amount"
        )
        pb = _load_panel(
            "daily_basic", start_ymd=start_date, end_ymd=end_date, value_col="pb"
        )
        if close.empty or volume.empty or amount.empty or pb.empty:
            return pd.DataFrame()
        ts_corr = close.T.rolling(10).corr(volume.T).T
        ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
        val = (
            _cross_zscore(_negate(pb))
            + _cross_zscore(_negate(ts_amt_std))
            + _cross_zscore(_negate(ts_corr))
        )
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. xa_qvix500_mom10_amt_corr
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "xa_qvix500_mom10_amt_corr", aliases=["XA_QVIX500_MOM10_AMT_CORR"]
)
class XaQvix500Mom10AmtCorrFactor(FactorBase):
    """跨资产风险状态 × 个股稳态动量。

    Formula: z(mul(negate(rv20), mom10)) + z(-amt_std_20) + z(-ts_corr_10)
    """

    name = "xa_qvix500_mom10_amt_corr"
    category = "strategy_a_novel"
    description = "跨资产风险×稳态动量"
    min_history = 25

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        amount = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="amount"
        )
        close_index = _load_index_series(start_ymd=start_date, end_ymd=end_date)
        if close.empty or volume.empty or amount.empty or close_index.empty:
            return pd.DataFrame()
        # CSI500 20d realized vol
        ret_idx = close_index.pct_change().fillna(0)
        rv20 = ret_idx.rolling(20).std(ddof=0) * np.sqrt(252)
        rv20 = rv20.reindex(close.index).ffill()
        # ts_mom = close - close.shift(10)
        ts_mom = close - close.shift(10)
        qvix_term = ts_mom.mul(-rv20, axis=0)

        ts_corr = close.T.rolling(10).corr(volume.T).T
        ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
        val = (
            _cross_zscore(qvix_term)
            + _cross_zscore(_negate(ts_amt_std))
            + _cross_zscore(_negate(ts_corr))
        )
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 4. val_pb_corr_only
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("val_pb_corr_only", aliases=["VAL_PB_CORR_ONLY"])
class ValPbCorrOnlyFactor(FactorBase):
    """价值备选 — 低PB + 价量稳定。

    Formula: z(-pb) + z(-ts_corr_10)
    """

    name = "val_pb_corr_only"
    category = "strategy_a_novel"
    description = "低PB+价量稳定（简洁版）"
    min_history = 15

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        pb = _load_panel(
            "daily_basic", start_ymd=start_date, end_ymd=end_date, value_col="pb"
        )
        if close.empty or volume.empty or pb.empty:
            return pd.DataFrame()
        ts_corr = close.T.rolling(10).corr(volume.T).T
        val = _cross_zscore(_negate(pb)) + _cross_zscore(_negate(ts_corr))
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 5. corr_c10_only
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("corr_c10_only", aliases=["CORR_C10_ONLY"])
class CorrC10OnlyFactor(FactorBase):
    """价量稳定（纯corr）— 极简 baseline。

    Formula: z(-ts_corr_10)
    """

    name = "corr_c10_only"
    category = "strategy_a_novel"
    description = "价量稳定（纯corr）"
    min_history = 15

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        if close.empty or volume.empty:
            return pd.DataFrame()
        ts_corr = close.T.rolling(10).corr(volume.T).T
        val = _cross_zscore(_negate(ts_corr))
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 6. corr_c10_vol60
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("corr_c10_vol60", aliases=["CORR_C10_VOL60"])
class CorrC10Vol60Factor(FactorBase):
    """价量稳定（含成交量稳定）— 中周期成交量稳定。

    Formula: z(-ts_corr_10) + z(-std(log(vol+1), 60d))
    """

    name = "corr_c10_vol60"
    category = "strategy_a_novel"
    description = "价量稳定+成交量稳定"
    min_history = 65

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        if close.empty or volume.empty:
            return pd.DataFrame()
        ts_corr = close.T.rolling(10).corr(volume.T).T
        ts_vol_std = np.log(volume + 1).T.rolling(60).std().T
        val = _cross_zscore(_negate(ts_corr)) + _cross_zscore(_negate(ts_vol_std))
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 7. llr_low_corr_amt
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("llr_low_corr_amt", aliases=["LLR_LOW_CORR_AMT"])
class LlrLowCorrAmtFactor(FactorBase):
    """低位压缩 + 价量稳定 + 成交额稳定。

    Formula: z(-price_z_60) + z(-ts_corr_10) + z(-amt_std_20)
    where price_z_60 = (close - mean_60) / std_60
    """

    name = "llr_low_corr_amt"
    category = "strategy_a_novel"
    description = "低位+价量稳定+成交额稳定"
    min_history = 65

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        amount = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="amount"
        )
        if close.empty or volume.empty or amount.empty:
            return pd.DataFrame()
        # Price z-score (60d)
        ts_mean = close.T.rolling(60).mean().T
        ts_std = close.T.rolling(60).std(ddof=0).T
        ts_z = (close - ts_mean) / ts_std.replace(0, np.nan)
        ts_corr = close.T.rolling(10).corr(volume.T).T
        ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
        val = (
            _cross_zscore(_negate(ts_z))
            + _cross_zscore(_negate(ts_corr))
            + _cross_zscore(_negate(ts_amt_std))
        )
        result = _cross_rank(val).fillna(0.5)
        return result.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# 8. v34a_simple
# ═══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register("v34a_simple", aliases=["V34A_SIMPLE"])
class V34aSimpleFactor(FactorBase):
    """低位窄幅价量背离小市值低换手（近似版，含行业中性化）。

    Formula:
      comp_a = z(-ts_corr)*0.40 + z(-narrow)*0.30 + z(-llr)*0.30
      full = z(comp_a)*0.55 + z(-circ_mv)*0.15 + z(-turnover)*0.15 + z(-outflow)*0.15
      result = rank(full) → industry neutralized
    """

    name = "v34a_simple"
    category = "strategy_a_novel"
    description = "低位窄幅价量背离小市值低换手"
    min_history = 65

    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        close = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="close"
        )
        volume = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="volume"
        )
        amount = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="amount"
        )
        high = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="high"
        )
        low = _load_panel(
            "stock_daily", start_ymd=start_date, end_ymd=end_date, value_col="low"
        )
        circ_mv = _load_panel(
            "daily_basic", start_ymd=start_date, end_ymd=end_date, value_col="circ_mv"
        )
        turnover_rate_f = _load_panel(
            "daily_basic",
            start_ymd=start_date,
            end_ymd=end_date,
            value_col="turnover_rate_f",
        )
        money_flow = _load_panel(
            "money_flow",
            start_ymd=start_date,
            end_ymd=end_date,
            value_col="large_net_inflow",
        )
        ind_map = _load_industry_map()

        if any(
            df.empty
            for df in [
                close,
                volume,
                amount,
                high,
                low,
                circ_mv,
                turnover_rate_f,
                money_flow,
            ]
        ):
            return pd.DataFrame()

        # Price-volume correlation
        ts_corr = close.T.rolling(10).corr(volume.T).T
        # Narrow range: (high-low)/close, 20d mean
        narrow = ((high - low) / close).T.rolling(20).mean().T
        # LLR: (close - mean_60) / std_60
        ts_mean = close.T.rolling(60).mean().T
        ts_std = close.T.rolling(60).std(ddof=0).T
        llr = (close - ts_mean) / ts_std.replace(0, np.nan)

        # Composite A
        comp_a = (
            _cross_zscore(_negate(ts_corr)) * 0.40
            + _cross_zscore(_negate(narrow)) * 0.30
            + _cross_zscore(_negate(llr)) * 0.30
        )
        # Full composite
        val = (
            _cross_zscore(comp_a) * 0.55
            + _cross_zscore(_negate(circ_mv)) * 0.15
            + _cross_zscore(_negate(turnover_rate_f)) * 0.15
            + _cross_zscore(_negate(money_flow)) * 0.15
        )
        raw = _cross_rank(val).fillna(0.5)

        # Apply industry neutralization
        if ind_map:
            raw = _ind_neutralize(raw, ind_map)
            raw = raw.fillna(0.5)

        return raw.sort_index()


# ── Module manifest ──────────────────────────────────────────────────────────

_MODULE_FACTORS = [
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "val_pb_corr_only",
    "corr_c10_only",
    "corr_c10_vol60",
    "llr_low_corr_amt",
    "v34a_simple",
]
