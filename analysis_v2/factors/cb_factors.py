#!/usr/bin/env python3
"""Convertible bond alpha factors — research-validated, production-ready.

Factors:
  cb_premium           — conversion premium (negated), OOS ~-0.045
  cb_double_low        — dual-low 0.6×rank(price)+0.4×rank(premium), IS +0.094
  cb_ytm               — yield to maturity (-bond_premium proxy), IS +0.132
  cb_delta             — equity sensitivity cv/(cv+bv), IS -0.104
  cb_premium_reversal  — premium 20d reversal
  cb_underlying_momentum — 60d underlying stock momentum
  cb_implied_vol_skew  — ATM IV / avg(ITM+OTM IV) - 1
  cb_size_anomaly      — small-cap CB anomaly, rank(-balance)

Data: data/cb/cb_daily.parquet (long format).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)
_CATEGORY = "convertible_bond"
_CB_DATA_PATH = Path.cwd() / "data" / "cb" / "cb_daily.parquet"

_cb_cache: pd.DataFrame | None = None
_cb_cache_key: str | None = None


def _load_cb_raw() -> pd.DataFrame | None:
    global _cb_cache, _cb_cache_key
    ck = str(_CB_DATA_PATH)
    if _cb_cache is not None and _cb_cache_key == ck:
        return _cb_cache
    if not _CB_DATA_PATH.exists():
        logger.warning("CB data not found at %s", _CB_DATA_PATH)
        return None
    try:
        df = pd.read_parquet(_CB_DATA_PATH)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        _cb_cache = df
        _cb_cache_key = ck
        logger.info(
            "Loaded CB data: %d rows, %d bonds",
            len(df),
            df["symbol"].nunique() if "symbol" in df.columns else 0,
        )
        return df
    except Exception as e:
        logger.warning("Failed to load CB data: %s", e)
        return None


def _to_wide(df, value_col, date_col="date", symbol_col="symbol"):
    if df is None or df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(
        index=date_col, columns=symbol_col, values=value_col, aggfunc="first"
    )
    wide.index = pd.to_datetime(wide.index)
    return wide


def _cs_rank(wide):
    return wide.apply(
        lambda row: pd.Series(
            stats.rankdata(row.values, method="average", nan_policy="omit"),
            index=row.index,
        ),
        axis=1,
    )


# --- Panel compute functions ---


def _compute_cb_premium_panel():
    df = _load_cb_raw()
    if df is None or df.empty or "conversion_premium" not in df.columns:
        return None
    return -_to_wide(df, "conversion_premium")


def _compute_cb_double_low_panel():
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    if {"close", "conversion_premium"} - set(df.columns):
        return None
    result = []
    for date, grp in df.groupby("date"):
        if len(grp) < 5:
            continue
        price_rank = stats.rankdata(
            grp["close"].fillna(np.inf).values, method="average"
        )
        prem_rank = stats.rankdata(
            grp["conversion_premium"].fillna(np.inf).values, method="average"
        )
        combined = 0.6 * price_rank + 0.4 * prem_rank
        result.append(pd.Series(combined, index=grp["symbol"].to_numpy(), name=date))
    if not result:
        return None
    wide = pd.concat(result, axis=1).T
    wide.index = pd.to_datetime(wide.index)
    wide.index.name = "date"
    return -wide


def _compute_cb_ytm_panel():
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    if "bond_yield_to_maturity" in df.columns:
        return _to_wide(df, "bond_yield_to_maturity")
    if "bond_premium" in df.columns:
        return -_to_wide(df, "bond_premium")
    return None


def _compute_cb_delta_panel():
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    if "delta" in df.columns:
        delta_w = _to_wide(df, "delta")
        if not delta_w.empty:
            return delta_w
    if "conversion_value" in df.columns and "bond_value" in df.columns:
        wide_cv = _to_wide(df, "conversion_value")
        wide_bv = _to_wide(df, "bond_value")
        if not wide_cv.empty and not wide_bv.empty:
            return wide_cv / (wide_cv + wide_bv.replace(0, np.nan))
    return None


def _compute_cb_premium_reversal_panel():
    df = _load_cb_raw()
    if df is None or df.empty or "conversion_premium" not in df.columns:
        return None
    wide = _to_wide(df, "conversion_premium")
    if wide.empty:
        return None
    return _cs_rank(-wide.diff(20))


def _compute_cb_underlying_momentum_panel():
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    if "underlying_close" not in df.columns:
        if "conversion_value" in df.columns and "convert_price" in df.columns:
            mask = df["convert_price"].notna() & (df["convert_price"] > 0)
            df = df.copy()
            df.loc[mask, "underlying_close"] = (
                df.loc[mask, "conversion_value"] * df.loc[mask, "convert_price"] / 100.0
            )
    if "underlying_close" not in df.columns:
        return None
    wide = _to_wide(df, "underlying_close")
    if wide.empty:
        return None
    return _cs_rank(wide.diff(60))


def _compute_cb_implied_vol_skew_panel():
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    required = {"conversion_value", "bond_value", "conversion_premium"}
    if required - set(df.columns):
        return None
    wide_cv = _to_wide(df, "conversion_value")
    wide_bv = _to_wide(df, "bond_value")
    wide_prem = _to_wide(df, "conversion_premium")
    if wide_cv.empty or wide_bv.empty or wide_prem.empty:
        return None
    result = pd.DataFrame(index=wide_cv.index, columns=wide_cv.columns, dtype=float)
    for date in wide_cv.index:
        cv = wide_cv.loc[date]
        bv = wide_bv.loc[date]
        prem = wide_prem.loc[date]
        moneyness = cv / bv.replace(0, np.nan)
        atm = (moneyness > 0.95) & (moneyness < 1.05)
        itm = moneyness >= 1.05
        otm = moneyness < 0.95
        iv = prem.abs()
        atm_iv = iv[atm].median()
        itm_iv = iv[itm].median()
        otm_iv = iv[otm].median()
        if pd.isna(atm_iv) or pd.isna(itm_iv) or pd.isna(otm_iv):
            result.loc[date] = np.nan
            continue
        avg_wing = (itm_iv + otm_iv) / 2.0
        if avg_wing == 0:
            result.loc[date] = np.nan
            continue
        skew = atm_iv / avg_wing - 1.0
        for sym in wide_cv.columns:
            result.loc[date, sym] = skew if (sym in atm.index and atm[sym]) else -skew
    return result.astype(float)


def _compute_cb_size_anomaly_panel():
    info_path = Path.cwd() / "data" / "cb" / "cb_static_info.parquet"
    if not info_path.exists():
        return None
    try:
        info = pd.read_parquet(info_path)
    except Exception:
        return None
    if "balance" not in info.columns or "symbol" not in info.columns:
        return None
    balance_map = info.set_index("symbol")["balance"].dropna().to_dict()
    if not balance_map:
        return None
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    result = []
    for date, grp in df.groupby("date"):
        balances = pd.Series(
            {sym: balance_map.get(sym, np.nan) for sym in grp["symbol"].unique()}
        ).dropna()
        if balances.empty:
            continue
        ranks = stats.rankdata(-balances.values, method="average")
        result.append(pd.Series(ranks, index=balances.index, name=date))
    if not result:
        return None
    wide = pd.concat(result, axis=1).T
    wide.index = pd.to_datetime(wide.index)
    wide.index.name = "date"
    return wide


# --- FactorBase subclasses ---


class _CBPanelFactor(FactorBase):
    category = _CATEGORY
    min_history = 5
    cross_sectional = True
    _panel_fn = None

    def _load_panel(self):
        if self._panel_fn is None:
            return None
        return self._panel_fn()

    def compute(self, symbol, end_date=None, **kwargs):
        df = self._load_panel()
        if df is None or symbol not in df.columns:
            return pd.Series(dtype=float)
        result = df[symbol].dropna()
        if end_date is not None:
            result = result.loc[: pd.Timestamp(end_date)]
        return result

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        df = self._load_panel()
        if df is None:
            return pd.DataFrame(columns=symbols)
        common = [s for s in symbols if s in df.columns]
        if not common:
            return pd.DataFrame(columns=symbols)
        result = df[common].copy()
        if start_date is not None:
            result = result.loc[pd.Timestamp(start_date) :]
        if end_date is not None:
            result = result.loc[: pd.Timestamp(end_date)]
        return result


@FactorRegistry.register("cb_premium", aliases=["CB_PREMIUM"])
class CBPremiumFactor(_CBPanelFactor):
    name = "cb_premium"
    description = "可转债转股溢价率（负向，越低越便宜）"
    _panel_fn = staticmethod(_compute_cb_premium_panel)


@FactorRegistry.register("cb_double_low", aliases=["CB_DOUBLE_LOW"])
class CBDoubleLowFactor(_CBPanelFactor):
    name = "cb_double_low"
    description = "可转债双低策略（0.6价格+0.4溢价率）"
    _panel_fn = staticmethod(_compute_cb_double_low_panel)


@FactorRegistry.register("cb_ytm", aliases=["CB_YTM"])
class CBYTMFactor(_CBPanelFactor):
    name = "cb_ytm"
    description = "可转债到期收益率（-bond_premium代理）"
    _panel_fn = staticmethod(_compute_cb_ytm_panel)


@FactorRegistry.register("cb_delta", aliases=["CB_DELTA"])
class CBDeltaFactor(_CBPanelFactor):
    name = "cb_delta"
    description = "可转债Delta（cv/(cv+bv)）"
    _panel_fn = staticmethod(_compute_cb_delta_panel)


@FactorRegistry.register("cb_premium_reversal", aliases=["CB_PREMIUM_REV"])
class CBPremiumReversalFactor(_CBPanelFactor):
    name = "cb_premium_reversal"
    description = "可转债溢价率20日反转"
    _panel_fn = staticmethod(_compute_cb_premium_reversal_panel)


@FactorRegistry.register("cb_underlying_momentum", aliases=["CB_UNDERLYING_MOM"])
class CBUnderlyingMomentumFactor(_CBPanelFactor):
    name = "cb_underlying_momentum"
    description = "可转债正股60日动量（cs_rank）"
    _panel_fn = staticmethod(_compute_cb_underlying_momentum_panel)


@FactorRegistry.register("cb_implied_vol_skew", aliases=["CB_IV_SKEW"])
class CBImpliedVolSkewFactor(_CBPanelFactor):
    name = "cb_implied_vol_skew"
    description = "可转债IV偏度（ATM/avg(ITM+OTM)-1）"
    _panel_fn = staticmethod(_compute_cb_implied_vol_skew_panel)


@FactorRegistry.register("cb_size_anomaly", aliases=["CB_SIZE_ANOMALY"])
class CBSizeAnomalyFactor(_CBPanelFactor):
    name = "cb_size_anomaly"
    description = "可转债小盘超额收益（rank(-balance)）"
    _panel_fn = staticmethod(_compute_cb_size_anomaly_panel)


def _compute_cb_dist_to_conv_panel():
    """Distance to conversion: underlying_close / convert_price - 1, cross-sectional rank.

    Negative IC — bonds trading below conversion price have higher future returns
    (distressed pricing mean-reversion). OOS 20d IC=-0.082, -30% decay vs IS.
    """
    df = _load_cb_raw()
    if df is None or df.empty:
        return None
    if {"underlying_close", "convert_price"} - set(df.columns):
        return None
    wide_underlying = _to_wide(df, "underlying_close")
    wide_conv_price = _to_wide(df, "convert_price")
    if wide_underlying.empty or wide_conv_price.empty:
        return None
    # 使用 np.nan 替代 pd.NA，避免 nullable 类型传染到下游 _cs_rank
    dist_raw = wide_underlying / wide_conv_price.replace(0, np.nan) - 1.0
    return _cs_rank(dist_raw)


@FactorRegistry.register("cb_dist_to_conv", aliases=["CB_DIST_TO_CONV"])
class CBDistToConvFactor(_CBPanelFactor):
    name = "cb_dist_to_conv"
    description = "可转债距离转股价（正股/转股价-1, cs_rank），OOS 20d IC=-0.082"
    _panel_fn = staticmethod(_compute_cb_dist_to_conv_panel)
