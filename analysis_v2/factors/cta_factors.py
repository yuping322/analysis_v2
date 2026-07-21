#!/usr/bin/env python3
"""CTA cross-asset futures factors.

Research-validated from QuantGPT CTA basis evaluations.

Factors:
  cta_roll_proxy — Roll yield proxy (settle-close)/settle, OOS 5d IC=+0.023
  cta_oi_signal  — OI momentum, open_interest 20d % change (sign-flip risk OOS)
  cta_basis_z    — Basis z-score (close/settle-1) 60d normalized (weak)

Data: analysis_v2/data_cache/futures_cta/{symbol}.parquet
Commodities: I, CU, HC, FG, EB, SP, BU, AL, AG, SM, SF, PK, RM, A, PB
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)
_CATEGORY = "cta_futures"
_FUTURES_DIR = Path(__file__).resolve().parent.parent.parent / "data_cache" / "futures_cta"

def _discover_commodities() -> list[str]:
    """Auto-discover all available commodity symbols from parquet files in data_cache/futures_cta/."""
    if not _FUTURES_DIR.exists():
        return []
    return sorted([p.stem for p in _FUTURES_DIR.glob("*.parquet")])

_panel_cache: Optional[dict] = None


def _load_futures_panels():
    """Load close, settle, oi wide panels. Cached."""
    global _panel_cache
    if _panel_cache is not None:
        return _panel_cache

    close_dict, settle_dict, oi_dict = {}, {}, {}
    for sym in _discover_commodities():
        fp = _FUTURES_DIR / f"{sym}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").set_index("date")
            if "close" in df.columns:
                close_dict[sym] = df["close"]
            if "settle" in df.columns:
                settle_dict[sym] = df["settle"]
            if "open_interest" in df.columns:
                oi_dict[sym] = df["open_interest"]
        except Exception as e:
            logger.warning("CTA load %s: %s", sym, e)

    close_w = pd.DataFrame(close_dict).sort_index()
    settle_w = pd.DataFrame(settle_dict).sort_index()
    oi_w = pd.DataFrame(oi_dict).sort_index()
    _panel_cache = {"close": close_w, "settle": settle_w, "oi": oi_w}
    logger.info("CTA panels loaded: %d commodities, %d dates",
                len(close_dict), len(close_w))
    return _panel_cache


def _compute_cta_roll_proxy():
    panels = _load_futures_panels()
    s = panels["settle"]
    c = panels["close"]
    return (s - c) / s.replace(0, np.nan)


def _compute_cta_oi_signal():
    panels = _load_futures_panels()
    return panels["oi"].pct_change(20)


def _compute_cta_basis_z():
    panels = _load_futures_panels()
    c = panels["close"]
    s = panels["settle"]
    basis = c / s.replace(0, np.nan) - 1.0
    b_mean = basis.rolling(60, min_periods=20).mean()
    b_std = basis.rolling(60, min_periods=20).std()
    return (basis - b_mean) / b_std.replace(0, np.nan)


# --- FactorBase subclasses ---

class _CTAPanelFactor(FactorBase):
    category = _CATEGORY
    min_history = 60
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
            result = result.loc[:pd.Timestamp(end_date)]
        return result

    def compute_batch(self, symbols, end_date=None, serial=False,
                      start_date=None, **kwargs):
        df = self._load_panel()
        if df is None:
            return pd.DataFrame(columns=symbols)
        common = [s for s in symbols if s in df.columns]
        if not common:
            return pd.DataFrame(columns=symbols)
        result = df[common].copy()
        if start_date is not None:
            result = result.loc[pd.Timestamp(start_date):]
        if end_date is not None:
            result = result.loc[:pd.Timestamp(end_date)]
        return result


@FactorRegistry.register("cta_roll_proxy", aliases=["CTA_ROLL_PROXY"])
class CTARollProxyFactor(_CTAPanelFactor):
    """Roll yield proxy: (settle-close)/settle. OOS 5d IC=+0.023."""
    name = "cta_roll_proxy"
    description = "CTA展期收益率代理（结算-收盘）/结算"
    _panel_fn = staticmethod(_compute_cta_roll_proxy)


@FactorRegistry.register("cta_oi_signal", aliases=["CTA_OI_SIGNAL"])
class CTAOISignalFactor(_CTAPanelFactor):
    """OI momentum: open_interest 20d pct change. Sign-flip risk OOS."""
    name = "cta_oi_signal"
    description = "CTA持仓量动量（20日变化率）"
    _panel_fn = staticmethod(_compute_cta_oi_signal)


@FactorRegistry.register("cta_basis_z", aliases=["CTA_BASIS_Z"])
class CTABasisZFactor(_CTAPanelFactor):
    """Basis z-score: (close/settle-1) 60d z-score. Weak OOS."""
    name = "cta_basis_z"
    description = "CTA基差Z分数（60日滚动标准化）"
    _panel_fn = staticmethod(_compute_cta_basis_z)
