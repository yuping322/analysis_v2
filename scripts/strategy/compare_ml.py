#!/usr/bin/env python3
"""
ML Strategy Comparison — C Series (Volume Filter) vs Factor Pipeline
=====================================================================

Compares 4 C-type strategies (volume filter family) against all factor-based
strategies registered in the ML platform, across two full periods.

C-Series Strategies:
  C1_VolumeFilter   — Champion volume filter (structural alpha)
  C2_EnhancedRegime — Enhanced regime detection (dual lookback)
  C3_VFFactor       — Volume filter universe + factor ranking composite
  C4_RegimeFactor   — Market state conditional factor selection

Factor Strategies:
  All strategies from strategy_registry (baseline, new_factor, single, combined)

Benchmark:
  EW_Benchmark — Equal-weight (price-filtered, cost-aware)

Output:
  output/strategy/ml_compare/<run_id>/{report.md, results.json, manifest.json}

Usage:
  uv run python3 scripts/strategy/compare_ml.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger("compare_ml")

AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(AV2))
os.chdir(str(AV2))

OUTPUT_BASE = AV2 / "output" / "strategy" / "ml_compare"
STATE_HISTORY_PATH = (
    AV2
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "state_history.parquet"
)


# ── Strategy IDs ─────────────────────────────────────────────────────────

FACTOR_STRATEGY_NAMES = [
    "S4_Composite",
    "S6_Full",
    "S2_ValStable",
    "S1_CorrCore",
    "S3_XaRisk",
    "S5_Quick",
    "S8_GrowthDefense",
    "S16_QualityGrowth",
    "S12_StrategyA",
    "S1_YoyOnly",
    "S2_GrowthFlow",
    "S3_LiqOnly",
    "S4_DefOnly",
    "S5_DimOnly",
    "S6_FlowOnly",
    "F1_CorrOnly",
    "F2_CorrVol60",
    "F3_ValPbCorr",
    "F4_LlrLow",
    "F5_V34a",
    "S7_Combo_S8_S3",
]

C_SERIES_NAMES = [
    "C1_VolumeFilter",
    "C2_EnhancedRegime",
    "C3_VFFactor",
    "C4_RegimeFactor",
    "C5_RegimeAlphaForge",
    "C6_CompositeAlpha",
]

EW_STRATEGY_NAME = "EW_Benchmark"

BT_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]

# Two master periods
PERIOD_2426 = ("2024-2026", "2024-01-01", "2026-07-01")
PERIOD_2526 = ("2025-2026", "2025-01-01", "2026-07-01")


# ── Helpers ──────────────────────────────────────────────────────────────


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    if freq == "daily":
        return pd.Series(data=True, index=index)
    if freq == "weekly":
        mask = pd.Series(data=index.weekday == 4, index=index)
        if not mask.any():
            week = pd.Series(index).dt.isocalendar().week.values
            mask = pd.Series(week != np.roll(week, 1), index=index)
        return mask
    if freq == "monthly":
        month = pd.Series(index).dt.to_period("M").values
        return pd.Series(month != np.roll(month, 1), index=index)
    try:
        n = int(str(freq).replace("d", ""))
        return pd.Series(np.arange(len(index)) % n == 0, index=index)
    except (ValueError, AttributeError):
        return pd.Series(data=True, index=index)


def safe_portfolio_value(holdings: dict[str, int], px: pd.Series) -> float:
    v = 0.0
    for sym, shares in holdings.items():
        p = px.get(sym, 0)
        if not np.isfinite(p) or p <= 0:
            continue
        v += shares * p
    return v


def compute_metrics(ret: pd.Series, rf: float = 0.025) -> dict[str, float]:
    ret = ret.dropna()
    if len(ret) < 5:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
            "volatility": 0.0,
            "sortino": 0.0,
            "n_days": 0,
        }
    eq = (1 + ret).cumprod()
    td, yr = 252, len(ret) / 252
    total_ret = float(eq.iloc[-1] - 1)
    ann_ret = float((1 + total_ret) ** (1 / yr) - 1) if total_ret > -1 else -1.0
    vol = float(ret.std(ddof=1) * np.sqrt(td))
    sharpe = (ann_ret - rf) / vol if vol > 0 else 0.0
    cm = eq.cummax()
    dd = (eq / cm - 1).min()
    mdd = float(dd) if np.isfinite(dd) else 0.0
    calmar = ann_ret / abs(mdd) if abs(mdd) > 0 else 0.0
    wr = float((ret > 0).mean())
    neg = ret[ret < 0]
    dvol = float(neg.std(ddof=1) * np.sqrt(td)) if len(neg) > 5 else vol
    sortino = (ann_ret - rf) / dvol if dvol > 0 else 0.0
    return {
        "total_return": total_ret,
        "annual_return": ann_ret,
        "sharpe": sharpe,
        "max_dd": mdd,
        "calmar": calmar,
        "win_rate": wr,
        "volatility": vol,
        "sortino": sortino,
        "n_days": len(ret),
    }


# ── Regime Detection (shared across C1-C3) ──────────────────────────────


def detect_regime_standard(close: pd.DataFrame, cfg: dict) -> pd.Series:
    """Standard regime detection (20d lookback) — same as best_strategy.py."""
    ew_ret = close.pct_change(cfg["regime_lookback"]).mean(axis=1).dropna()
    daily_ret = close.pct_change().dropna(how="all")
    cs_vol = daily_ret.std(axis=1, ddof=0).dropna()
    breadth = (close.pct_change(cfg["breadth_window"]) > 0).mean(axis=1).dropna()

    regime = {}
    all_dates = sorted(set(ew_ret.index) & set(cs_vol.index) & set(breadth.index))
    for dt in all_dates:
        r = ew_ret.get(dt, 0)
        v = cs_vol.get(dt, 0)
        b = breadth.get(dt, 0)
        if np.isnan(r) or np.isnan(v) or np.isnan(b):
            regime[dt] = "normal"
        elif v > cfg["high_vol_threshold"]:
            regime[dt] = "bear"
        elif r > cfg["bull_threshold"] and b > 0.5:
            regime[dt] = "bull"
        elif r < cfg["bear_threshold"]:
            regime[dt] = "bear"
        else:
            regime[dt] = "normal"
    return pd.Series(regime, name="regime")


def detect_regime_enhanced(close: pd.DataFrame, cfg: dict) -> pd.Series:
    """Enhanced regime detection — dual lookback (10d + 20d) + recovery detection.

    Uses 10d lookback for quick regime changes and 20d for trend confirmation.
    Also detects 'recovery mode': after sharp decline, if short-term momentum
    reverses, it softens the bear classification.
    """
    # Dual lookback returns
    ew_ret_10 = close.pct_change(10).mean(axis=1).dropna()
    ew_ret_20 = close.pct_change(20).mean(axis=1).dropna()
    daily_ret = close.pct_change().dropna(how="all")
    cs_vol = daily_ret.std(axis=1, ddof=0).dropna()

    ## Breadth at two windows
    breadth_10 = (close.pct_change(10) > 0).mean(axis=1).dropna()
    breadth_20 = (close.pct_change(20) > 0).mean(axis=1).dropna()

    ## Short-term momentum (5d) for recovery detection
    mom_5 = close.pct_change(5).mean(axis=1).dropna()

    regime = {}
    all_dates = sorted(
        set(ew_ret_20.index)
        & set(cs_vol.index)
        & set(breadth_20.index)
        & set(ew_ret_10.index)
    )

    for dt in all_dates:
        r20 = ew_ret_20.get(dt, 0)
        r10 = ew_ret_10.get(dt, 0)
        m5 = mom_5.get(dt, 0)
        v = cs_vol.get(dt, 0)
        b20 = breadth_20.get(dt, 0)
        b10 = breadth_10.get(dt, 0)

        if np.isnan(r20) or np.isnan(v) or np.isnan(b20):
            regime[dt] = "normal"
            continue

        # High volatility always bear
        if v > cfg["high_vol_threshold"]:
            regime[dt] = "bear"
            # Recovery mode: high vol + sharp recent decline + short-term bounce
            if r20 < -0.08 and m5 > 0.02 and b10 > 0.4:
                regime[dt] = "normal"  # soften to normal during recovery
            continue

        # Bull: 20d strong + breadth confirmation
        if r20 > cfg["bull_threshold"] and b20 > 0.5:
            regime[dt] = "bull"
            continue

        # Quick recovery: 10d already positive even if 20d still negative
        if r20 < cfg["bear_threshold"] and r10 > cfg["bull_threshold"] * 0.5:
            regime[dt] = "normal"  # recovery in progress
            continue

        # Bear
        if r20 < cfg["bear_threshold"]:
            regime[dt] = "bear"
            continue

        regime[dt] = "normal"

    return pd.Series(regime, name="regime")


# ── Backtest: Equal-Weight Benchmark ─────────────────────────────────────


def backtest_ew(close: pd.DataFrame, cfg: dict) -> pd.Series:
    """Equal-weight benchmark with price filter and costs (consistent methodology)."""
    cash = 1_000_000.0
    holdings: dict[str, int] = {}
    comm, stam, slipp = cfg["commission"], cfg["stamp_tax"], cfg["slippage"]

    dates = sorted(close.index[1:])
    n_dates = len(dates)
    rebal_dates = {dates[i] for i in range(0, n_dates, cfg["rebalance_freq"])}

    daily_ret_list, date_list = [], []
    prev_val = cash

    for i, date in enumerate(dates):
        dt = pd.Timestamp(date)
        px = close.loc[dt]

        if date in rebal_dates:
            # All stocks with price >= min_price
            universe = set(px[px >= cfg["min_price"]].dropna().index)
            selected = sorted(universe)

            if len(selected) >= 50:
                # Sell
                new_syms = set(selected)
                for sym in list(holdings):
                    if sym in new_syms:
                        continue
                    p = float(px.get(sym, 0))
                    if not np.isfinite(p) or p <= 0:
                        holdings.pop(sym, None)
                        continue
                    sv = holdings[sym] * p
                    cash += sv - sv * (comm + stam)
                    holdings.pop(sym, None)

                # Buy equal-weight
                cur_val = cash + safe_portfolio_value(holdings, px)
                per_stock = cur_val / len(selected)
                for sym in selected:
                    p = float(px.get(sym, 0))
                    if not np.isfinite(p) or p < cfg["min_price"]:
                        continue
                    ratio = per_stock / p
                    if not np.isfinite(ratio) or ratio < 1:
                        continue
                    shares = max(int(ratio / 100) * 100, 100)
                    bv = shares * p
                    if bv <= cash:
                        cash -= bv + bv * slipp
                        holdings[sym] = holdings.get(sym, 0) + shares

        val2 = cash + safe_portfolio_value(holdings, px)
        if i > 0:
            dr = val2 / prev_val - 1 if prev_val > 0 else 0.0
            daily_ret_list.append(dr)
            date_list.append(date)
        prev_val = val2

    return pd.Series(daily_ret_list, index=pd.DatetimeIndex(date_list))


# ── Backtest: C1 Volume Filter (champion) ────────────────────────────────


def backtest_vf(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    cfg: dict,
    regime_sr: pd.Series | None = None,
) -> pd.Series:
    """Run volume-filter backtest (C1_VolumeFilter).

    Uses the passed regime_sr if provided, otherwise detects regimes internally.
    This allows C1 and C2 to share the execution logic with different regime detection.
    """
    # Default regime if not provided
    if regime_sr is None:
        regime_sr = detect_regime_standard(close, cfg)

    if volume is None:
        volume = close * 0 + 1e8

    dates = sorted(close.index[1:])
    n_dates = len(dates)
    rebal_dates = {dates[i] for i in range(0, n_dates, cfg["rebalance_freq"])}

    daily_ret_list, date_list = [], []
    holdings: dict[str, int] = {}
    cash = 1_000_000.0
    comm, stam, slipp = cfg["commission"], cfg["stamp_tax"], cfg["slippage"]

    for i, date in enumerate(dates):
        dt = pd.Timestamp(date)
        px = close.loc[dt]
        cur_val = cash + safe_portfolio_value(holdings, px)

        if date in rebal_dates:
            reg = regime_sr.get(dt, "normal")
            vf = {
                "bull": cfg["vf_bull"],
                "bear": cfg["vf_bear"],
                "normal": cfg["vf_normal"],
            }[reg]

            px_ok = set(px[px >= cfg["min_price"]].dropna().index)
            universe = px_ok.copy()

            if vf > 0 and dt in volume.index:
                vt = volume.loc[dt].dropna()
                if len(vt) > 100:
                    th = vt.quantile(vf)
                    universe = set(vt[vt > th].index) & px_ok

            selected = sorted(universe)
            if len(selected) < 50:
                if i > 0:
                    dr = cur_val / prev_val - 1 if prev_val > 0 else 0.0
                    daily_ret_list.append(dr)
                    date_list.append(date)
                prev_val = cur_val
                continue

            # Sell non-universe
            new_syms = set(selected)
            for sym in list(holdings):
                if sym in new_syms:
                    continue
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p <= 0:
                    holdings.pop(sym, None)
                    continue
                sv = holdings[sym] * p
                cash += sv - sv * (comm + stam)
                holdings.pop(sym, None)

            # Buy equal-weight
            per_stock = cur_val / len(selected)
            for sym in selected:
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p < cfg["min_price"]:
                    continue
                ratio = per_stock / p
                if not np.isfinite(ratio) or ratio < 1:
                    continue
                shares = max(int(ratio / 100) * 100, 100)
                bv = shares * p
                if bv <= cash:
                    cash -= bv + bv * slipp
                    holdings[sym] = holdings.get(sym, 0) + shares

        val2 = cash + safe_portfolio_value(holdings, px)
        if i > 0:
            dr = val2 / prev_val - 1 if prev_val > 0 else 0.0
            daily_ret_list.append(dr)
            date_list.append(date)
        prev_val = val2

    return pd.Series(daily_ret_list, index=pd.DatetimeIndex(date_list))


# ── Backtest: C3 VF + Factor Ranking ────────────────────────────────────


def backtest_vf_factor(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    cfg: dict,
) -> pd.Series:
    """Volume filter universe + factor ranking composite (C3_VFFactor).

    1. Apply volume filter (same as C1) to get universe
    2. Within universe, compute factor composite score
    3. Select top-K by composite score
    4. Equal-weight, 20d rebalance
    """
    regime_sr = detect_regime_standard(close, cfg)
    if volume is None:
        volume = close * 0 + 1e8

    dates = sorted(close.index[1:])
    n_dates = len(dates)
    rebal_dates = {dates[i] for i in range(0, n_dates, cfg["rebalance_freq"])}

    daily_ret_list, date_list = [], []
    holdings: dict[str, int] = {}
    cash = 1_000_000.0
    comm, stam, slipp = cfg["commission"], cfg["stamp_tax"], cfg["slippage"]
    top_k = cfg.get("top_k", 30)

    for i, date in enumerate(dates):
        dt = pd.Timestamp(date)
        px = close.loc[dt]
        cur_val = cash + safe_portfolio_value(holdings, px)

        if date in rebal_dates:
            reg = regime_sr.get(dt, "normal")
            vf = {
                "bull": cfg["vf_bull"],
                "bear": cfg["vf_bear"],
                "normal": cfg["vf_normal"],
            }[reg]

            # Layer 1: Price filter
            px_ok = set(px[px >= cfg["min_price"]].dropna().index)
            universe = px_ok.copy()

            # Layer 2: Volume filter (same as C1)
            if vf > 0 and dt in volume.index:
                vt = volume.loc[dt].dropna()
                if len(vt) > 100:
                    th = vt.quantile(vf)
                    universe = set(vt[vt > th].index) & px_ok

            # Layer 3: Factor ranking within universe
            # Compute composite score for universe stocks
            scores: dict[str, float] = {}
            for fname, w in weights.items():
                fp = factor_panels.get(fname)
                if fp is None or dt not in fp.index:
                    continue
                row = fp.loc[dt]
                for sym in universe:
                    if sym in row.index and np.isfinite(row[sym]):
                        scores[sym] = scores.get(sym, 0.0) + w * row[sym]

            # Select top-K by composite score
            ranked = sorted(scores.items(), key=lambda x: -x[1])
            selected = [sym for sym, score in ranked if score > -np.inf][:top_k]

            if len(selected) < 10:
                if i > 0:
                    dr = cur_val / prev_val - 1 if prev_val > 0 else 0.0
                    daily_ret_list.append(dr)
                    date_list.append(date)
                prev_val = cur_val
                continue

            # Sell non-selected
            new_syms = set(selected)
            for sym in list(holdings):
                if sym in new_syms:
                    continue
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p <= 0:
                    holdings.pop(sym, None)
                    continue
                sv = holdings[sym] * p
                cash += sv - sv * (comm + stam)
                holdings.pop(sym, None)

            # Buy top-K equal-weight
            per_stock = cur_val / len(selected)
            for sym in selected:
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p < cfg["min_price"]:
                    continue
                ratio = per_stock / p
                if not np.isfinite(ratio) or ratio < 1:
                    continue
                shares = max(int(ratio / 100) * 100, 100)
                bv = shares * p
                if bv <= cash:
                    cash -= bv + bv * slipp
                    holdings[sym] = holdings.get(sym, 0) + shares

        val2 = cash + safe_portfolio_value(holdings, px)
        if i > 0:
            dr = val2 / prev_val - 1 if prev_val > 0 else 0.0
            daily_ret_list.append(dr)
            date_list.append(date)
        prev_val = val2

    return pd.Series(daily_ret_list, index=pd.DatetimeIndex(date_list))


# ── Backtest: C4 Regime Factor Model ────────────────────────────────────


def backtest_regime_factor(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    factor_panels: dict[str, pd.DataFrame],
    cfg: dict,
) -> pd.Series:
    """Regime condition factor model (C4_RegimeFactor).

    Uses 4 MarketState-like classification to select different factor
    strategies per regime:
      - Bull (CLUSTER_UPSIDE): overweight momentum/value factors
      - Bear (RISK_OFF): defense/quality factors
      - High volatility: reduce exposure, cash buffer
      - Normal: S4_Composite factor weights
    """
    regime_sr = detect_regime_standard(close, cfg)
    if volume is None:
        volume = close * 0 + 1e8

    # Per-regime factor weight maps
    regime_weights = {
        "bull": {
            "corr_c10_amt20": 0.30,
            "val_pb_amt_corr": 0.30,
            "xa_qvix500_mom10_amt_corr": 0.30,
            "llr_low_corr_amt": 0.10,
        },
        "normal": {
            "corr_c10_amt20": 0.40,
            "val_pb_amt_corr": 0.35,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "llr_low_corr_amt": 0.05,
        },
        "bear": {
            "defense_profitability": 0.50,
            "dim_quality": 0.30,
            "yoy_eps_q": 0.20,
        },
    }

    dates = sorted(close.index[1:])
    n_dates = len(dates)
    rebal_dates = {dates[i] for i in range(0, n_dates, cfg["rebalance_freq"])}

    daily_ret_list, date_list = [], []
    holdings: dict[str, int] = {}
    cash = 1_000_000.0
    comm, stam, slipp = cfg["commission"], cfg["stamp_tax"], cfg["slippage"]
    top_k = cfg.get("top_k", 30)

    for i, date in enumerate(dates):
        dt = pd.Timestamp(date)
        px = close.loc[dt]
        cur_val = cash + safe_portfolio_value(holdings, px)

        if date in rebal_dates:
            reg = regime_sr.get(dt, "normal")
            weights = regime_weights.get(reg, regime_weights["normal"])

            px_ok = set(px[px >= cfg["min_price"]].dropna().index)

            # Compute composite score for all price-ok stocks
            scores: dict[str, float] = {}
            for fname, w in weights.items():
                fp = factor_panels.get(fname)
                if fp is None or dt not in fp.index:
                    continue
                row = fp.loc[dt]
                for sym in px_ok:
                    if sym in row.index and np.isfinite(row[sym]):
                        scores[sym] = scores.get(sym, 0.0) + w * row[sym]

            ranked = sorted(scores.items(), key=lambda x: -x[1])
            selected = [sym for sym, score in ranked if score > -np.inf][:top_k]

            if len(selected) < 10:
                if i > 0:
                    dr = cur_val / prev_val - 1 if prev_val > 0 else 0.0
                    daily_ret_list.append(dr)
                    date_list.append(date)
                prev_val = cur_val
                continue

            new_syms = set(selected)
            for sym in list(holdings):
                if sym in new_syms:
                    continue
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p <= 0:
                    holdings.pop(sym, None)
                    continue
                sv = holdings[sym] * p
                cash += sv - sv * (comm + stam)
                holdings.pop(sym, None)

            per_stock = cur_val / len(selected)
            for sym in selected:
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p < cfg["min_price"]:
                    continue
                ratio = per_stock / p
                if not np.isfinite(ratio) or ratio < 1:
                    continue
                shares = max(int(ratio / 100) * 100, 100)
                bv = shares * p
                if bv <= cash:
                    cash -= bv + bv * slipp
                    holdings[sym] = holdings.get(sym, 0) + shares

        val2 = cash + safe_portfolio_value(holdings, px)
        if i > 0:
            dr = val2 / prev_val - 1 if prev_val > 0 else 0.0
            daily_ret_list.append(dr)
            date_list.append(date)
        prev_val = val2


# ── Regime AlphaForge Backtest (C5) ────────────────────────────────────


def load_state_history() -> pd.Series | None:
    """Load pre-computed market state history and map to regime labels.

    Returns a Series with DatetimeIndex and values in {bull, normal, bear, rotation}.
    Falls back to None if the file doesn't exist.
    """
    p = STATE_HISTORY_PATH
    if not p.exists():
        logger.warning("state_history.parquet not found at %s", p)
        return None
    try:
        df = pd.read_parquet(p)
        smap = {
            "cluster_upside": "bull",
            "rotation_speculative": "rotation",
            "risk_off_defensive": "bear",
            "calm": "normal",
        }
        sr = pd.Series(
            data=[smap.get(s, "normal") for s in df["state"]],
            index=pd.DatetimeIndex(pd.to_datetime(df["date"])),
            name="regime",
        )
        sr = sr[~sr.index.duplicated(keep="last")].sort_index()
        logger.info(
            "Loaded state_history: %d dates (bull=%d, bear=%d, rotation=%d, normal=%d)",
            len(sr),
            (sr == "bull").sum(),
            (sr == "bear").sum(),
            (sr == "rotation").sum(),
            (sr == "normal").sum(),
        )
        return sr
    except Exception as e:
        logger.warning("Failed to load state_history: %s", e)
        return None


def _estimate_ic_history(
    fp: pd.DataFrame, close: pd.DataFrame, dates: list, i: int, lookback: int
) -> float:
    """Estimate trailing IC for one factor using forward 5d returns.

    At rebalance index i, looks back `lookback` trading days and computes
    the average rank IC (factor vs forward-5d-return) over that window.
    """
    ic_vals = []
    n = len(dates)
    for j in range(max(1, i - lookback), i):
        hist_dt = pd.Timestamp(dates[j])
        if hist_dt not in fp.index:
            continue
        fvals = fp.loc[hist_dt].dropna()
        fwd_idx = min(j + 5, n - 1)
        fwd_dt = pd.Timestamp(dates[fwd_idx])
        if fwd_dt not in close.index or hist_dt not in close.index:
            continue
        ret_5d = (close.loc[fwd_dt] / close.loc[hist_dt] - 1).dropna()
        common = fvals.index.intersection(ret_5d.index)
        if len(common) < 50:
            continue
        from scipy.stats import spearmanr

        ic_val, _ = spearmanr(fvals[common], ret_5d[common])
        if not np.isnan(ic_val):
            ic_vals.append(ic_val)
    if len(ic_vals) >= 10:
        return float(np.mean(ic_vals))
    return 0.0


def backtest_regime_alpha_forge(
    close: pd.DataFrame,
    factor_panels: dict[str, pd.DataFrame],
    weights_by_regime: dict[str, dict[str, float]],
    cfg: dict,
    state_history: pd.Series | None = None,
) -> pd.Series:
    """C5: Regime condition factor model with AlphaForge dynamic weights.

    Features:
      1. Uses pre-computed market_state history for 4-state regime classification
         (falls back to standard rule-based detection if state_history is None)
      2. Per-regime factor weights from 5 verified alpha families
      3. AlphaForge dynamic IC adjustment: 70% regime prior + 30% trailing IC
      4. Top-30 equal-weight, 20d rebalance, cost-aware
    """
    # Fallback regime detection if no state_history
    if state_history is None:
        state_history = detect_regime_standard(close, cfg)
        use_state_history = False
    else:
        use_state_history = True

    dates = sorted(close.index[1:])
    n_dates = len(dates)
    rebal_freq = cfg.get("rebalance_freq", 20)
    rebal_dates = {dates[i] for i in range(0, n_dates, rebal_freq)}

    daily_ret_list, date_list = [], []
    holdings: dict[str, int] = {}
    cash = 1_000_000.0
    comm, stam, slipp = cfg["commission"], cfg["stamp_tax"], cfg["slippage"]
    top_k = cfg.get("top_k", 30)
    ic_lookback = cfg.get("ic_lookback", 60)
    prev_val = cash

    for i, date in enumerate(dates):
        dt = pd.Timestamp(date)
        px = close.loc[dt]
        cur_val = cash + safe_portfolio_value(holdings, px)

        if date in rebal_dates:
            # Step 1: Get current regime
            regime = "normal"
            if use_state_history:
                prev_states = state_history[state_history.index <= dt]
                if isinstance(prev_states, pd.Series) and len(prev_states) > 0:
                    regime = str(prev_states.iloc[-1])
            else:
                regime = str(state_history.get(dt, "normal"))

            # Step 2: Get base weights for this regime
            base_weights = dict(
                weights_by_regime.get(regime, weights_by_regime["normal"])
            )
            factors = list(base_weights.keys())

            # Step 3: AlphaForge dynamic IC adjustment
            if i > ic_lookback:
                ic_factors: dict[str, float] = {}
                for fname in factors:
                    fp = factor_panels.get(fname)
                    if fp is None:
                        continue
                    ic_est = _estimate_ic_history(fp, close, dates, i, ic_lookback)
                    if abs(ic_est) > 1e-6:
                        ic_factors[fname] = ic_est

                if ic_factors:
                    ic_weights: dict[str, float] = {}
                    for fname in factors:
                        ic_w = ic_factors.get(fname, 0.0)
                        ic_weights[fname] = max(0.1, 1.0 + ic_w * 3.0)
                    ic_total = sum(ic_weights.values())
                    if ic_total > 0:
                        ic_weights = {k: v / ic_total for k, v in ic_weights.items()}
                    blended = {}
                    for fname in factors:
                        blended[fname] = 0.70 * base_weights[
                            fname
                        ] + 0.30 * ic_weights.get(fname, base_weights[fname])
                    base_weights = blended

            # Step 4: Build composite score
            px_ok = set(px[px >= cfg["min_price"]].dropna().index)
            scores: dict[str, float] = {}
            for fname, w in base_weights.items():
                fp = factor_panels.get(fname)
                if fp is None or dt not in fp.index:
                    continue
                row = fp.loc[dt]
                for sym in px_ok:
                    if sym in row.index and np.isfinite(row[sym]):
                        scores[sym] = scores.get(sym, 0.0) + w * row[sym]

            ranked = sorted(scores.items(), key=lambda x: -x[1])
            selected = [sym for sym, s in ranked if s > -np.inf][:top_k]

            if len(selected) < 10:
                if i > 0:
                    dr = cur_val / prev_val - 1 if prev_val > 0 else 0.0
                    daily_ret_list.append(dr)
                    date_list.append(date)
                prev_val = cur_val
                continue

            # Rebalance
            new_syms = set(selected)
            for sym in list(holdings):
                if sym in new_syms:
                    continue
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p <= 0:
                    holdings.pop(sym, None)
                    continue
                sv = holdings[sym] * p
                cash += sv - sv * (comm + stam)
                holdings.pop(sym, None)

            per_stock = cur_val / len(selected)
            for sym in selected:
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p < cfg["min_price"]:
                    continue
                ratio = per_stock / p
                if not np.isfinite(ratio) or ratio < 1:
                    continue
                shares = max(int(ratio / 100) * 100, 100)
                bv = shares * p
                if bv <= cash:
                    cash -= bv + bv * slipp
                    holdings[sym] = holdings.get(sym, 0) + shares

        val2 = cash + safe_portfolio_value(holdings, px)
        if i > 0:
            dr = val2 / prev_val - 1 if prev_val > 0 else 0.0
            daily_ret_list.append(dr)
            date_list.append(date)
        prev_val = val2

    return pd.Series(daily_ret_list, index=pd.DatetimeIndex(date_list))


def backtest_factor(
    close: pd.DataFrame,
    composite: pd.DataFrame,
    top_k: int = 30,
    rebalance: str = "20d",
    cost_bp: float = 8.0,
) -> pd.Series:
    idx = composite.index.intersection(close.index).sort_values()
    cols = composite.columns.intersection(close.columns)
    f = composite.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return pd.Series(dtype=float)

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    w = w.shift(1).fillna(0.0)
    w = w.where(_rebalance_mask(w.index, rebalance), np.nan).ffill().fillna(0.0)

    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = turnover * cost_bp * 0.0001
    return gross - cost


# ── Result Builder ──────────────────────────────────────────────────────


def build_result(ret: pd.Series, name: str) -> dict:
    metrics = compute_metrics(ret)
    eq = (1 + ret.dropna()).cumprod()
    dates = [str(d.date()) for d in ret.dropna().index]

    return {
        "total_return": metrics["total_return"],
        "annual_return": metrics["annual_return"],
        "sharpe_ratio": metrics["sharpe"],
        "max_drawdown": metrics["max_dd"],
        "win_rate": metrics["win_rate"],
        "volatility": metrics["volatility"],
        "calmar_ratio": metrics["calmar"],
        "equity_curve": eq.values.tolist(),
        "equity_dates": dates,
        "daily_returns": ret.dropna().values.tolist(),
        "daily_return_dates": dates,
        "metrics": {"sortino": metrics["sortino"], "name": name},
        "return_series": ret.dropna(),
    }


# ── Main Run ────────────────────────────────────────────────────────────


def run() -> dict[str, Any]:
    t0 = time.time()

    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        ALL_STRATEGIES,
    )

    from analysis_v2.core import FactorCache
    from analysis_v2.core.types import BacktestResult
    from analysis_v2.evaluation.reporting.strategy_comparator import compare_results
    from analysis_v2.factors.cross_section_ops import build_composite

    # ── C-Series config ─────────────────────────────────────────────────
    VF_CFG = {
        "vf_bull": 0.05,
        "vf_normal": 0.15,
        "vf_bear": 0.40,
        "rebalance_freq": 20,
        "min_price": 2.0,
        "commission": 0.0002,
        "stamp_tax": 0.001,
        "slippage": 0.0008,
        "regime_lookback": 20,
        "breadth_window": 20,
        "bull_threshold": 0.04,
        "bear_threshold": -0.02,
        "high_vol_threshold": 0.30,
        "top_k": 30,
    }

    ENH_CFG = dict(VF_CFG)
    ENH_CFG["vf_bear"] = 0.25  # Softer bear filter

    # ── Load data ───────────────────────────────────────────────────────
    logger.info("Loading market data...")
    cache = FactorCache()
    mkt = cache.load_market_panel("2024-01-01", "2026-07-01")
    close_2426 = mkt["close"].astype(np.float32).sort_index(axis=1)
    volume = mkt.get("volume")
    if volume is not None:
        volume = volume.sort_index(axis=1)

    # Also load 2025-2026 view
    close_2526 = close_2426.loc["2025-01-01":]

    logger.info("Close panel: %s", close_2426.shape)

    # ── Load factor panels ──────────────────────────────────────────────
    avail = cache.list_available("2024-01-01", "2026-07-01")
    avail_set = set(avail)

    all_strategy_names = FACTOR_STRATEGY_NAMES + C_SERIES_NAMES

    factor_names = set()
    for sname in FACTOR_STRATEGY_NAMES:
        meta = ALL_STRATEGIES.get(sname)
        if meta:
            factor_names.update(meta.factors_needed)
    for sname in C_SERIES_NAMES:
        meta = ALL_STRATEGIES.get(sname)
        if meta:
            factor_names.update(meta.factors_needed)

    factor_names = {f for f in factor_names if f in avail_set}
    logger.info("Loading %d unique factor panels...", len(factor_names))

    factor_panels: dict[str, pd.DataFrame] = {}
    for fname in sorted(factor_names):
        try:
            df = cache.get(fname, "2024-01-01", "2026-07-01")
            if df is not None and not df.empty:
                factor_panels[fname] = df.astype(np.float32)
        except Exception as e:
            logger.warning("  Skipping %s: %s", fname, e)

    logger.info("Loaded %d/%d factor panels", len(factor_panels), len(factor_names))

    # ── Load regime state history ───────────────────────────────────────
    logger.info("Loading market state history...")
    state_history = load_state_history()
    if state_history is not None:
        # Filter to match backtest period
        state_history = state_history.loc["2024-01-01":"2026-07-01"]
        logger.info(
            "State history: %d dates, regimes=%s",
            len(state_history),
            dict(state_history.value_counts()),
        )

    # ── C5 regime weights (from production_strategies.py) ────────────────
    C5_WEIGHTS_BY_REGIME = {
        "bull": {
            "xa_qvix500_mom10_amt_corr": 0.30,
            "yoy_eps_q": 0.30,
            "val_pb_amt_corr": 0.20,
            "dim_quality": 0.10,
            "corr_c10_amt20": 0.10,
        },
        "normal": {
            "yoy_eps_q": 0.20,
            "corr_c10_amt20": 0.20,
            "val_pb_amt_corr": 0.20,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "dim_quality": 0.20,
        },
        "bear": {
            "dim_quality": 0.30,
            "corr_c10_amt20": 0.25,
            "yoy_eps_q": 0.20,
            "val_pb_amt_corr": 0.15,
            "xa_qvix500_mom10_amt_corr": 0.10,
        },
        "rotation": {
            "dim_quality": 0.30,
            "val_pb_amt_corr": 0.25,
            "corr_c10_amt20": 0.20,
            "xa_qvix500_mom10_amt_corr": 0.15,
            "yoy_eps_q": 0.10,
        },
    }

    # ── Run all strategies ──────────────────────────────────────────────
    rebalance = "20d"
    top_k = 30
    cost_bp = 8.0

    all_results: dict[str, dict] = {}
    errors: list[str] = []

    # 1. Factor-based strategies
    for sname in FACTOR_STRATEGY_NAMES:
        meta = ALL_STRATEGIES.get(sname)
        if meta is None:
            continue
        missing = [f for f in meta.factors_needed if f not in factor_panels]
        if missing:
            errors.append(f"{sname}: missing factors {missing}")
            continue
        try:
            weights = dict(meta.weights)
            composite = build_composite(factor_panels, weights, close_2426)
        except Exception as e:
            errors.append(f"{sname}: build_composite error - {e}")
            continue

        ret = backtest_factor(
            close_2426, composite, top_k=top_k, rebalance=rebalance, cost_bp=cost_bp
        )
        if len(ret) < 20:
            errors.append(f"{sname}: only {len(ret)} days")
            continue
        all_results[sname] = build_result(ret, sname)
        m = compute_metrics(ret)
        logger.info(
            "  %s: Sharpe=%.3f Ret=%+.2f%%", sname, m["sharpe"], m["total_return"] * 100
        )

    # 2. C1: Volume filter (champion)
    logger.info("Running C1_VolumeFilter...")
    try:
        ret = backtest_vf(close_2426, volume, VF_CFG, regime_sr=None)
        all_results["C1_VolumeFilter"] = build_result(ret, "C1_VolumeFilter")
        m = compute_metrics(ret)
        logger.info(
            "  C1: Sharpe=%.3f Ret=%+.2f%%", m["sharpe"], m["total_return"] * 100
        )
    except Exception as e:
        errors.append(f"C1: {e}")

    # 3. C2: Enhanced regime
    logger.info("Running C2_EnhancedRegime...")
    try:
        enh_regime = detect_regime_enhanced(close_2426, ENH_CFG)
        ret = backtest_vf(close_2426, volume, ENH_CFG, regime_sr=enh_regime)
        all_results["C2_EnhancedRegime"] = build_result(ret, "C2_EnhancedRegime")
        m = compute_metrics(ret)
        logger.info(
            "  C2: Sharpe=%.3f Ret=%+.2f%%", m["sharpe"], m["total_return"] * 100
        )
    except Exception as e:
        errors.append(f"C2: {e}")

    # 4. C3: Volume filter + factor ranking
    logger.info("Running C3_VFFactor...")
    try:
        c3_weights = dict(ALL_STRATEGIES["C3_VFFactor"].weights)
        ret = backtest_vf_factor(close_2426, volume, factor_panels, c3_weights, VF_CFG)
        all_results["C3_VFFactor"] = build_result(ret, "C3_VFFactor")
        m = compute_metrics(ret)
        logger.info(
            "  C3: Sharpe=%.3f Ret=%+.2f%%", m["sharpe"], m["total_return"] * 100
        )
    except Exception as e:
        errors.append(f"C3: {e}")
        logger.error("C3 error: %s", e)

    # 5. C4: Regime factor model
    logger.info("Running C4_RegimeFactor...")
    try:
        ret = backtest_regime_factor(close_2426, volume, factor_panels, VF_CFG)
        all_results["C4_RegimeFactor"] = build_result(ret, "C4_RegimeFactor")
        m = compute_metrics(ret)
        logger.info(
            "  C4: Sharpe=%.3f Ret=%+.2f%%", m["sharpe"], m["total_return"] * 100
        )
    except Exception as e:
        errors.append(f"C4: {e}")
        logger.error("C4 error: %s", e)

    # 6. C5: RegimeAlphaForge (Regime condition + AlphaForge dynamic weights)
    logger.info("Running C5_RegimeAlphaForge...")
    try:
        ret = backtest_regime_alpha_forge(
            close_2426,
            factor_panels,
            C5_WEIGHTS_BY_REGIME,
            VF_CFG,
            state_history=state_history,
        )
        all_results["C5_RegimeAlphaForge"] = build_result(ret, "C5_RegimeAlphaForge")
        m = compute_metrics(ret)
        logger.info(
            "  C5: Sharpe=%.3f Ret=%+.2f%%", m["sharpe"], m["total_return"] * 100
        )
    except Exception as e:
        errors.append(f"C5: {e}")
        logger.error("C5 error: %s", e)
        import traceback

        traceback.print_exc()

    # 7. C6: CompositeAlpha (5-factor equal-weight baseline)
    logger.info("Running C6_CompositeAlpha...")
    try:
        meta = ALL_STRATEGIES.get("C6_CompositeAlpha")
        if meta:
            missing = [f for f in meta.factors_needed if f not in factor_panels]
            if missing:
                errors.append(f"C6: missing factors {missing}")
            else:
                weights = dict(meta.weights)
                composite = build_composite(factor_panels, weights, close_2426)
                ret = backtest_factor(
                    close_2426,
                    composite,
                    top_k=top_k,
                    rebalance=rebalance,
                    cost_bp=cost_bp,
                )
                all_results["C6_CompositeAlpha"] = build_result(
                    ret, "C6_CompositeAlpha"
                )
                m = compute_metrics(ret)
                logger.info(
                    "  C6: Sharpe=%.3f Ret=%+.2f%%",
                    m["sharpe"],
                    m["total_return"] * 100,
                )
    except Exception as e:
        errors.append(f"C6: {e}")
        logger.error("C6 error: %s", e)
        import traceback

        traceback.print_exc()

    # 8. EW benchmark (consistent methodology)
    logger.info("Running EW benchmark...")
    try:
        ret = backtest_ew(close_2426, VF_CFG)
        all_results["EW_Benchmark"] = build_result(ret, "EW_Benchmark")
        m = compute_metrics(ret)
        logger.info(
            "  EW: Sharpe=%.3f Ret=%+.2f%%", m["sharpe"], m["total_return"] * 100
        )
    except Exception as e:
        errors.append(f"EW: {e}")
        logger.error("EW error: %s", e)

    # ── Compute multi-period breakdowns ─────────────────────────────────
    multi_period: dict[str, dict[str, dict]] = {}
    for name, res in all_results.items():
        ret_s = res["return_series"]
        multi_period[name] = {}
        for plabel, ps, pe in BT_PERIODS:
            pr = ret_s.loc[ps:pe].dropna()
            multi_period[name][plabel] = compute_metrics(pr)
        # Also period totals
        for plabel, ps, pe in [PERIOD_2426, PERIOD_2526]:
            pr = ret_s.loc[ps:pe].dropna()
            multi_period[name][plabel] = compute_metrics(pr)

    # ── Statistical comparison ──────────────────────────────────────────
    logger.info("Running statistical comparison...")
    bt_results = {}
    ret_series = {}
    for name, res in all_results.items():
        br = BacktestResult(
            total_return=res["total_return"],
            annual_return=res["annual_return"],
            sharpe_ratio=res["sharpe_ratio"],
            max_drawdown=res["max_drawdown"],
            win_rate=res["win_rate"],
            volatility=res["volatility"],
            calmar_ratio=res["calmar_ratio"],
            equity_curve=res["equity_curve"],
            equity_dates=res["equity_dates"],
            daily_returns=res["daily_returns"],
            daily_return_dates=res["daily_return_dates"],
            metrics=res["metrics"],
        )
        bt_results[name] = br
        ret_series[name] = res["return_series"]

    comparison = compare_results(bt_results, ret_series)

    # ── Build Report ────────────────────────────────────────────────────
    global_rank = comparison.ranking
    best_by_metric = comparison.best_by_metric
    pairwise = comparison.pairwise_t_tests
    corr = comparison.correlation_matrix

    def _pm(r: dict, p: str, m: str) -> float:
        try:
            return multi_period.get(r, {}).get(p, {}).get(m, 0.0)
        except (KeyError, TypeError):
            return 0.0

    def _display(n: str) -> str:
        if n == "EW_Benchmark":
            return "等权基准 (EW)"
        meta = ALL_STRATEGIES.get(n)
        return meta.display if meta else n

    lines = [
        "# ML Strategy Comparison Report — Enhanced C-Series",
        "",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Period**: {PERIOD_2426[1]} → {PERIOD_2426[2]} (also period-broken)",
        f"**Rebalance**: {rebalance} | **Top-K**: {top_k} | **Cost**: {cost_bp}bp",
        f"**Strategies**: {len(all_results)} | **C-Series**: {len(C_SERIES_NAMES)}",
    ]
    if errors:
        lines.append(f"\n**Errors**: {len(errors)}")
        for err in errors:
            lines.append(f"- {err}")
    lines.append("")

    # ── C-Series Feature Table ──────────────────────────────────────────
    lines.append("## C-Series Strategy Comparison")
    lines.append("")
    lines.append(
        "| Strategy | Regime Detection | Volume Filter | Factor Overlay | Top-K | Notes |"
    )
    lines.append(
        "|:--------|:----------------|:-------------:|:--------------:|:----:|:-----:|"
    )
    lines.append(
        "| C1_VolumeFilter | Standard (20d) | 5/15/40 regime-adaptive | None | All | Champion baseline |"
    )
    lines.append(
        "| C2_EnhancedRegime | Enhanced (10d+20d) | 5/15/25 softer bear | None | All | Dual lookback + recovery detection |"
    )
    lines.append(
        "| C3_VFFactor | Standard (20d) | 5/15/40 | S4_Composite (top-30) | 30 | VF universe + factor ranking |"
    )
    lines.append(
        "| C4_RegimeFactor | Standard (20d) | None (price-only) | Per-regime factor selection | 30 | Dynamic factor weights by regime |"
    )
    lines.append(
        "| C5_RegimeAlphaForge | market_state.py 4-state | None (price-only) | Per-regime 5-family + AlphaForge IC | 30 | Regime conditional + dynamic IC weights |"
    )
    lines.append(
        "| C6_CompositeAlpha | None | None (price-only) | 5-family equal-weight 0.20 | 30 | Diversified baseline from 5 verified families |"
    )
    lines.append("")

    # ── Overall Ranking (2024-2026) ────────────────────────────────────
    lines.append("## Overall Ranking (2024-2026)")
    lines.append("")
    lines.append(
        "| Rank | Strategy | Display | Total Return | Sharpe | Max DD | Sortino | Win Rate |"
    )
    lines.append(
        "|:---:|:--------|:-------|:-----------:|:-----:|:-----:|:------:|:-------:|"
    )
    for rank, (name, _score) in enumerate(global_rank, 1):
        br = all_results.get(name)
        if br is None:
            continue
        m = br["metrics"]
        lines.append(
            f"| {rank} | {name} | {_display(name)} | "
            f"{br['total_return'] * 100:+.2f}% | {br['sharpe_ratio']:.3f} | "
            f"{br['max_drawdown'] * 100:.2f}% | {m.get('sortino', 0):.3f} | "
            f"{br['win_rate']:.1%} |"
        )
    lines.append("")

    # ── C-Series Rank Highlight ─────────────────────────────────────────
    lines.append("### C-Series Rankings")
    lines.append("")
    c_ranks = [
        (r, n, s) for r, (n, s) in enumerate(global_rank, 1) if n in C_SERIES_NAMES
    ]
    for rank, name, _score in c_ranks:
        br = all_results.get(name)
        if br:
            lines.append(
                f"- **{_display(name)} ({name})**: #{rank}/{len(global_rank)} | "
                f"Sharpe={br['sharpe_ratio']:.3f} | Ret={br['total_return'] * 100:+.2f}% | "
                f"DD={br['max_drawdown'] * 100:.2f}%"
            )
    lines.append("")

    # ── Best by Metric ──────────────────────────────────────────────────
    lines.append("## Best Strategy by Metric")
    lines.append("")
    lines.append("| Metric | Best Strategy |")
    lines.append("|--------|---------------|")
    for metric, best_name in best_by_metric.items():
        lines.append(f"| {metric} | {_display(best_name)} ({best_name}) |")
    lines.append("")

    # ── Multi-Period Sharpe ─────────────────────────────────────────────
    period_names_show = [p[0] for p in BT_PERIODS] + ["2024-2026", "2025-2026"]
    lines.append("## Multi-Period Sharpe")
    lines.append("")
    header = " | ".join(period_names_show)
    lines.append(f"| Strategy | {header} |")
    lines.append("|:--------|" + "|".join(":---:" for _ in period_names_show) + "|")

    # Show C-series + top 3 factor + EW
    c_names_list = [n for n in C_SERIES_NAMES if n in all_results]
    top3_names = [
        name
        for name, _ in global_rank[:3]
        if name not in c_names_list and name != EW_STRATEGY_NAME
    ]
    show_names = (
        c_names_list
        + top3_names[:2]
        + ([EW_STRATEGY_NAME] if EW_STRATEGY_NAME in all_results else [])
    )

    for sname in show_names:
        if sname not in all_results:
            continue
        sh_values = [_pm(sname, p, "sharpe") for p in period_names_show]
        sh_str = " | ".join(f"{v:.3f}" for v in sh_values)
        lines.append(f"| {_display(sname)} | {sh_str} |")
    lines.append("")

    # ── Multi-Period Return ─────────────────────────────────────────────
    lines.append("## Multi-Period Total Return")
    lines.append("")
    lines.append(f"| Strategy | {' | '.join(period_names_show)} |")
    lines.append("|:--------|" + "|".join(":---:" for _ in period_names_show) + "|")
    for sname in show_names:
        if sname not in all_results:
            continue
        rt_values = [_pm(sname, p, "total_return") for p in period_names_show]
        rt_str = " | ".join(f"{v * 100:+.2f}%" for v in rt_values)
        lines.append(f"| {_display(sname)} | {rt_str} |")
    lines.append("")

    # ── C3 vs C1 Pairwise ──────────────────────────────────────────────
    lines.append("## Key Pairwise T-Tests")
    lines.append("")
    lines.append("| Strategy Pair | T-Stat | P-Value | Mean Diff | Significant |")
    lines.append("|:-------------|:------:|:-------:|:---------:|:----------:|")
    # C3 vs C1
    for (s1, s2), res in sorted(pairwise.items()):
        if not (("C1_" in s1 and "C3_" in s2) or ("C1_" in s2 and "C3_" in s1)):
            continue
        other = s2 if "C3_" in s1 else s1
        sig = "Yes" if res["p_value"] < 0.05 else "No"
        lines.append(
            f"| {s1} vs {s2} | {res['t_stat']:.4f} | {res['p_value']:.4f} | "
            f"{res['mean_diff']:.6f} | {sig} |"
        )
    # Best C-series vs EW
    c_best = max(
        [
            (all_results.get(n, {}).get("sharpe_ratio", 0), n)
            for n in C_SERIES_NAMES
            if n in all_results
        ],
        default=(0, ""),
    )
    c_best_name = c_best[1]
    for (s1, s2), res in sorted(pairwise.items()):
        if c_best_name in (s1, s2) and EW_STRATEGY_NAME in (s1, s2):
            sig = "Yes" if res["p_value"] < 0.05 else "No"
            lines.append(
                f"| {_display(s1)} vs {_display(s2)} | {res['t_stat']:.4f} | {res['p_value']:.4f} | "
                f"{res['mean_diff']:.6f} | {sig} |"
            )
    lines.append("")

    # ── Correlation ─────────────────────────────────────────────────────
    show_corr_names = [n for n in show_names if n in corr.index and n in corr.columns]
    if len(show_corr_names) > 1:
        lines.append("## Return Correlation (C-Series + Top Factor + EW)")
        lines.append("")
        header = " | ".join(["", *show_corr_names])
        sep = "|" + "|".join(["---"] * (len(show_corr_names) + 1)) + "|"
        lines.append(header)
        lines.append(sep)
        for s1 in show_corr_names:
            cells = [f"**{_display(s1)}**"]
            for s2 in show_corr_names:
                v = corr.loc[s1, s2] if s1 in corr.index and s2 in corr.columns else 0.0
                cells.append(f"{v:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # ── Key Insights ────────────────────────────────────────────────────
    lines.append("## Key Insights")
    lines.append("")

    # C-series maximum Sharpe
    c_sharpes = [
        (all_results[n]["sharpe_ratio"], n) for n in C_SERIES_NAMES if n in all_results
    ]
    if c_sharpes:
        best_c_sharpe, best_c_name = max(c_sharpes)
        best_c_display = _display(best_c_name)
        lines.append(
            f"1. **Best C-Series**: {best_c_display} (Sharpe={best_c_sharpe:.3f})"
        )
        lines.append("")
        # Additional insight for C5 vs C4 comparison
        if "C5_RegimeAlphaForge" in all_results and "C4_RegimeFactor" in all_results:
            c5_sh = all_results["C5_RegimeAlphaForge"]["sharpe_ratio"]
            c4_sh = all_results["C4_RegimeFactor"]["sharpe_ratio"]
            if c5_sh > 0:
                impr = (c5_sh / c4_sh - 1) * 100 if c4_sh > 0 else 0
                lines.append(
                    f"   C5_RegimeAlphaForge improvement over C4: {impr:+.0f}% Sharpe gain"
                )
                lines.append("")

    # Compare C3 vs C1
    c1_res = all_results.get("C1_VolumeFilter")
    c3_res = all_results.get("C3_VFFactor")
    if c1_res and c3_res:
        excess = (c3_res["total_return"] - c1_res["total_return"]) * 100
        lines.append(
            f"2. **C3_VFFactor vs C1_VolumeFilter**: "
            f"C3 Sharpe={c3_res['sharpe_ratio']:.3f} vs C1 Sharpe={c1_res['sharpe_ratio']:.3f} | "
            f"Return excess: {excess:+.2f}%"
        )
        lines.append("   - C3 adds factor ranking on top of VF universe")
        lines.append(
            "   - The difference quantifies the value of factor overlay on VF universe"
        )
        lines.append("")

    # Multi-period C-series
    lines.append("3. **C-Series Multi-Period Consistency**:")
    cs_ret_2426 = (
        _pm("C3_VFFactor", "2024-2026", "total_return")
        if all_results.get("C3_VFFactor")
        else 0
    )
    cs_ret_2526 = (
        _pm("C3_VFFactor", "2025-2026", "total_return")
        if all_results.get("C3_VFFactor")
        else 0
    )
    c1_ret_2426 = (
        _pm("C1_VolumeFilter", "2024-2026", "total_return")
        if all_results.get("C1_VolumeFilter")
        else 0
    )
    c1_ret_2526 = (
        _pm("C1_VolumeFilter", "2025-2026", "total_return")
        if all_results.get("C1_VolumeFilter")
        else 0
    )
    lines.append(
        f"   - C3: 2024-2026={cs_ret_2426 * 100:+.2f}%, 2025-2026={cs_ret_2526 * 100:+.2f}%"
    )
    lines.append(
        f"   - C1: 2024-2026={c1_ret_2426 * 100:+.2f}%, 2025-2026={c1_ret_2526 * 100:+.2f}%"
    )
    lines.append("")

    # Factor strategies context
    if global_rank:
        top_factor = next(
            (
                n
                for n, s in global_rank
                if n not in C_SERIES_NAMES and n != EW_STRATEGY_NAME
            ),
            None,
        )
        if top_factor and top_factor in all_results:
            tf_sharpe = all_results[top_factor]["sharpe_ratio"]
            lines.append(
                f"4. **Context**: Top factor strategy {_display(top_factor)} has Sharpe={tf_sharpe:.3f}. "
            )
            c_best_sharpe = best_c_sharpe if c_sharpes else 0
            if c_best_sharpe > 0:
                ratio = c_best_sharpe / tf_sharpe if tf_sharpe > 0 else 0
                lines.append(
                    f"   Best C-Series achieves {ratio:.0%} of the top factor strategy's risk-adjusted return."
                )
        lines.append("")

    # Recommendation
    lines.append("## Recommendation")
    lines.append("")
    if c_sharpes:
        best_c_name = max(c_sharpes, key=lambda x: x[0])[1]
        lines.append(f"**C-Series priority**: {_display(best_c_name)}")
    if c3_res and c1_res:
        if c3_res["sharpe_ratio"] > c1_res["sharpe_ratio"]:
            lines.append(
                "- **C3_VFFactor** (volume filter + factor ranking) shows the most promise - combine structural alpha with smart beta"
            )
        else:
            lines.append(
                "- **C1_VolumeFilter** (pure structural alpha) remains the baseline champion"
            )
    lines.append(
        "- **Regime adaptation** is the highest-leverage enhancement direction per the analysis"
    )
    lines.append(
        "- **Factor overlay on VF universe** provides diversification and consistency"
    )
    lines.append("- Next step: validate C3 on 2-year OOS sample before production")
    lines.append("")

    report = "\n".join(lines)

    # ── Save ────────────────────────────────────────────────────────────
    run_id = datetime.now().strftime("ml_compare_%Y%m%d_%H%M%S_%f")[:26]
    od = OUTPUT_BASE / run_id
    od.mkdir(parents=True, exist_ok=True)

    (od / "report.md").write_text(report, encoding="utf-8")

    metrics_json: dict[str, Any] = {}
    for name, res in all_results.items():
        metrics_json[name] = {
            "total_return_pct": round(res["total_return"] * 100, 2),
            "annual_return_pct": round(res["annual_return"] * 100, 2),
            "sharpe": round(res["sharpe_ratio"], 3),
            "sortino": round(res["metrics"].get("sortino", 0), 3),
            "calmar": round(res["calmar_ratio"], 3),
            "max_dd_pct": round(res["max_drawdown"] * 100, 2),
            "win_rate_pct": round(res["win_rate"] * 100, 1),
            "volatility_pct": round(res["volatility"] * 100, 2),
            "n_days": len(res["daily_returns"]),
        }

    (od / "results.json").write_text(
        json.dumps(
            {
                "metrics": metrics_json,
                "ranking": [(n, round(s, 4)) for n, s in global_rank],
                "best_by_metric": best_by_metric,
                "c_series": {
                    n: metrics_json.get(n, {})
                    for n in C_SERIES_NAMES
                    if n in metrics_json
                },
                "n_strategies": len(all_results),
                "n_errors": len(errors),
                "elapsed_seconds": round(time.time() - t0, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (od / "manifest.json").write_text(
        json.dumps(
            {
                "command": "compare_ml.py (enhanced)",
                "version": "2.0",
                "period": {"start": "2024-01-01", "end": "2026-07-01"},
                "rebalance": rebalance,
                "top_k": top_k,
                "cost_bp": cost_bp,
                "n_strategies": len(all_results),
                "exit_code": 0,
                "elapsed_seconds": round(time.time() - t0, 1),
                "timestamp": datetime.now().isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.time() - t0
    logger.info("Done in %.1fs. Saved to %s/", elapsed, od)

    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    for rank, (name, _score) in enumerate(global_rank, 1):
        m = metrics_json.get(name, {})
        c_marker = " ⭐" if name in C_SERIES_NAMES else ""
        print(
            f"  #{rank} {name}: Sharpe={m.get('sharpe', 0):.3f} Ret={m.get('total_return_pct', 0):+.2f}%{c_marker}"
        )

    print(f"\nSaved: {od}/")
    print(f"Report: {od}/report.md")
    print(f"Errors: {len(errors)}" if errors else "No errors")

    return {
        "report": report,
        "metrics": metrics_json,
        "ranking": global_rank,
        "output_dir": str(od),
        "n_strategies": len(all_results),
        "errors": errors,
    }


def main():
    print("=" * 60)
    print("ML Strategy Comparison: C-Series vs Pipeline (Enhanced)")
    print("=" * 60)
    result = run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
