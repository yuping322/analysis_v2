#!/usr/bin/env python3
"""
Walk-Forward v7 — Prediction-First Hybrid Strategy.

Architecture (3 layers applied to PureAlpha):
  Layer 2 (Crash Protection)   — daily breadth check → immediate de-risk
  Layer 1 (Discrete Regime)    — 3-state market timing (defensive/neutral/offensive)
  Layer 0 (PureAlpha)          — monthly stock selection (unchanged from v6.1)

Compared strategies:
  1. PureAlpha (baseline)
  2. PA + RO v6.1 (handcrafted continuous signal)
  3. PA + Crash Protection (Layer 2 only)     ← NEW
  4. PA + Discrete Regime (Layer 1 only)      ← NEW
  5. PA + Crash + Regime (Layer 2+1 hybrid)   ← NEW (best candidate)

Key innovations:
  - Replace v6.1's continuous price_pos signal (zero predictive power) with
    event-driven breadth cluster detection
  - Discrete regime switching instead of slow percentile-based exposure
  - Layered architecture: crash overrides regime, not mixed in one signal
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

DATA_START = "2020-04-01"
DATA_END = "2026-06-30"

WINDOWS = [
    {
        "name": "w1_2022crash",
        "train": ("2020-06-01", "2021-12-31"),
        "test": ("2022-01-01", "2022-12-31"),
    },
    {
        "name": "w2_2022bear",
        "train": ("2021-01-01", "2022-06-30"),
        "test": ("2022-07-01", "2023-06-30"),
    },
    {
        "name": "w3_2023bottom",
        "train": ("2021-06-01", "2022-12-31"),
        "test": ("2023-01-01", "2023-12-31"),
    },
    {
        "name": "w4_2024recovery",
        "train": ("2022-01-01", "2023-06-30"),
        "test": ("2023-07-01", "2024-06-30"),
    },
    {
        "name": "w5_2024rally",
        "train": ("2022-06-01", "2023-12-31"),
        "test": ("2024-01-01", "2024-12-31"),
    },
    {
        "name": "w6_2025",
        "train": ("2023-01-01", "2024-06-30"),
        "test": ("2024-07-01", "2025-06-30"),
    },
    {
        "name": "w7_2025_2026",
        "train": ("2023-06-01", "2024-12-31"),
        "test": ("2025-01-01", "2025-12-31"),
    },
    {
        "name": "w8_2026",
        "train": ("2024-01-01", "2025-06-30"),
        "test": ("2025-07-01", "2026-06-30"),
    },
]

# Cost structure
COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0005
STAMP = 0.0005
ETF_COST = COMM * 2 + SLIP_E * 2  # 20bps
STOCK_COST = COMM * 2 + SLIP_S * 2 + STAMP  # 35bps
REGIME_COST = ETF_COST * 0.5  # 10bps per regime rebalance

# Layer 2 (Crash Protection) params
CRASH_ADV_THRESHOLD = 0.25  # adv_pct < this triggers crash check
CRASH_ADV_EXTREME = 0.15  # adv_pct < this triggers immediate crash
CRASH_CONSECUTIVE_DAYS = 2  # 2+ days below threshold → crash
CRASH_EXPOSURE = 0.20  # exposure during crash
CRASH_REENTRY_ADV = 0.35  # adv_pct > this to exit crash
CRASH_REENTRY_DAYS = 2  # consecutive days > threshold to exit

# Layer 1 (Discrete Regime) params
REGIME_FREQ = 3  # re-evaluate every 3 days
REGIME_ADV_OFFENSIVE = 0.70  # adv_pct > this → offensive
REGIME_ADV_DEFENSIVE = 0.30  # adv_pct < this → defensive
REGIME_VOL_HIGH_PCT = 0.80  # vol > 80th percentile
REGIME_VOL_LOW_PCT = 0.20  # vol < 20th percentile
REGIME_EXP_OFFENSIVE = 1.0  # full exposure
REGIME_EXP_NEUTRAL = 0.75  # moderate exposure
REGIME_EXP_DEFENSIVE = 0.40  # reduced exposure

# Layer 0 (PureAlpha) params
BROAD_TOP_N = 20
MIN_EX = 0.30

# v6.1 signal config (for comparison)
SP = {"w_pos": 0.50, "w_vol": 0.30, "w_mom": 0.20}
SW = {"pos": 60, "vs": 5, "vl": 20, "ms": 5, "ml": 20, "norm": 120}
RO_PCT_LOW = 35
RO_PCT_HIGH = 80

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/walkforward_v7_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}

# ═══════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════


def load_hs300() -> pd.Series:
    """Load HS300 index close (single-column Series indexed by date)."""
    df = C.execute(f"""
        SELECT date, close
        FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '{DATA_START}' AND date <= '{DATA_END}'
        ORDER BY date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"].astype(float)


def load_breadth() -> pd.DataFrame:
    """Load market breadth (advance/decline) from stock data.

    Returns DataFrame with columns: adv_pct, dec_pct, avg_ret, xsec_vol
    """
    df = C.execute(f"""
        SELECT date,
               CAST(COUNT(*) FILTER (WHERE change_pct > 0) AS DOUBLE) / COUNT(*) AS adv_pct,
               CAST(COUNT(*) FILTER (WHERE change_pct < 0) AS DOUBLE) / COUNT(*) AS dec_pct,
               AVG(change_pct) AS avg_ret,
               STDDEV(change_pct) AS xsec_vol,
               COUNT(*) AS total
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
          AND change_pct IS NOT NULL
        GROUP BY date HAVING total > 500
        ORDER BY date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def load_pit_lookup() -> tuple[dict, list[str]]:
    """Load PIT HS300 constituent lookup."""
    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    lu: dict = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        lu[dt] = set(pit_df[pit_df["trade_date"] == dt]["symbol"].str.upper().tolist())
    syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
    return lu, syms


def get_pit_stocks(dt, pit_lookup, close_cols):
    """Get HS300 constituents valid on date dt."""
    dt = pd.Timestamp(dt)
    avail = sorted(k for k in pit_lookup if k <= dt)
    return pit_lookup[avail[-1]] & close_cols if avail else close_cols


def load_stock_data(
    symbols: list[str], start: str, end: str
) -> tuple[pd.DataFrame, dict]:
    """Load stock close + valuation panels for given symbols."""
    ss = ", ".join(repr(s.upper()) for s in symbols)
    df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )

    dfv = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date,
               pb_ratio, pe_ratio, ps_ratio, pcf_ratio, peg_ratio,
               dv_ratio, turnover_ratio, market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    valuation = {}
    for col in [
        "pb_ratio",
        "pe_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "dv_ratio",
        "turnover_ratio",
        "market_cap",
    ]:
        val = (
            dfv.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
        valuation[col] = val
    return close, valuation


# ═══════════════════════════════════════════════════════════════
# Layer 2: Crash Protection (event-driven, daily check)
# ═══════════════════════════════════════════════════════════════


def compute_crash_exposures(breadth: pd.DataFrame) -> pd.Series:
    """Compute daily crash exposure from breadth data.

    Rules:
      - 2+ consecutive days adv_pct < CRASH_ADV_THRESHOLD → CRASH_EXPOSURE
      - Single day adv_pct < CRASH_ADV_EXTREME → CRASH_EXPOSURE
      - Stay in crash until re-entry condition met
      - Default = 1.0 (no crash)

    Returns Series[float] indexed by date.
    """
    exp = pd.Series(1.0, index=breadth.index)

    # Mark crash days
    breadth["adv_bad"] = (breadth["adv_pct"] < CRASH_ADV_THRESHOLD).astype(int)
    breadth["bad_streak"] = (
        breadth["adv_bad"]
        .groupby((breadth["adv_bad"] != breadth["adv_bad"].shift()).cumsum())
        .cumsum()
    )

    # Also mark extreme single days
    breadth["extreme"] = (breadth["adv_pct"] < CRASH_ADV_EXTREME).astype(int)

    # Crash trigger: 2+ consecutive bad OR single extreme
    crash_trigger = (breadth["bad_streak"] >= CRASH_CONSECUTIVE_DAYS) | (
        breadth["extreme"] == 1
    )
    breadth["crash_trigger"] = crash_trigger

    # Forward-fill crash state until re-entry
    in_crash = False
    good_days = 0
    for idx in breadth.index:
        if in_crash:
            # Check re-entry: 2 consecutive days adv_pct > reentry threshold
            if breadth.loc[idx, "adv_pct"] > CRASH_REENTRY_ADV:
                good_days += 1
                if good_days >= CRASH_REENTRY_DAYS:
                    in_crash = False
                    good_days = 0
                    exp.loc[idx] = 1.0
                    continue
            else:
                good_days = 0
            exp.loc[idx] = CRASH_EXPOSURE
        elif breadth.loc[idx, "crash_trigger"]:
            in_crash = True
            exp.loc[idx] = CRASH_EXPOSURE
        # else: stay at 1.0 (default)

    return exp


# ═══════════════════════════════════════════════════════════════
# Layer 1: Discrete Regime Classification (3-state)
# ═══════════════════════════════════════════════════════════════


def compute_regime_exposures(
    breadth: pd.DataFrame,
    hs300_ret: pd.Series,
) -> pd.Series:
    """Compute discrete regime exposures (3 states) from breadth + vol.

    States:
      - OFFENSIVE (1.0): adv_pct > 0.70 OR (adv_pct > 0.60 AND low vol)
      - DEFENSIVE (0.40): adv_pct < 0.30 OR (adv_pct < 0.40 AND high vol)
      - NEUTRAL (0.75): everything else

    Returns Series[float] indexed by date.
    """
    # Rolling vol of HS300 (5-day)
    vol_5d = hs300_ret.rolling(20, min_periods=5).std() * np.sqrt(250)
    vol_high = vol_5d > vol_5d.rolling(60, min_periods=20).quantile(REGIME_VOL_HIGH_PCT)
    vol_low = vol_5d < vol_5d.rolling(60, min_periods=20).quantile(REGIME_VOL_LOW_PCT)

    # Align indices
    dates = breadth.index.intersection(vol_5d.dropna().index)

    exp = pd.Series(0.75, index=dates, dtype=float)  # default: NEUTRAL

    for d in dates:
        adv = breadth.loc[d, "adv_pct"]
        is_high_vol = vol_high.get(d, False)
        is_low_vol = vol_low.get(d, False)

        # OFFENSIVE: strong breadth or moderate breadth + low vol
        if adv > REGIME_ADV_OFFENSIVE:
            exp.loc[d] = REGIME_EXP_OFFENSIVE
        elif adv > 0.60 and is_low_vol:
            exp.loc[d] = REGIME_EXP_OFFENSIVE
        # DEFENSIVE: weak breadth or weak breadth + high vol
        elif adv < REGIME_ADV_DEFENSIVE:
            exp.loc[d] = REGIME_EXP_DEFENSIVE
        elif adv < 0.40 and is_high_vol:
            exp.loc[d] = REGIME_EXP_DEFENSIVE
        # else: NEUTRAL (0.75)

    return exp


# ═══════════════════════════════════════════════════════════════
# Hybrid Strategy (Layer 2 + Layer 1 combined)
# ═══════════════════════════════════════════════════════════════


def compute_hybrid_exposures(
    breadth: pd.DataFrame,
    hs300_close: pd.Series,
) -> pd.Series:
    """Compute hybrid exposures: Layer 2 (crash) overrides Layer 1 (regime).

    Final exposure = crash_exposure ∩ regime_exposure
    (i.e., minimum of both, with crash dominance for extreme events)
    """
    hs300_ret = hs300_close.pct_change().fillna(0)

    crash_exp = compute_crash_exposures(breadth)
    regime_exp = compute_regime_exposures(breadth, hs300_ret)

    # Align indices
    common = crash_exp.index.intersection(regime_exp.index)
    hybrid = pd.Series(1.0, index=common)

    for d in common:
        c = crash_exp.get(d, 1.0)
        r = regime_exp.get(d, 1.0)
        # Crash protection dominates when triggered
        if c < 1.0:
            hybrid.loc[d] = c  # crash overrides
        else:
            hybrid.loc[d] = r  # regime otherwise

    return hybrid


# ═══════════════════════════════════════════════════════════════
# v6.1 Regime Overlay (for comparison)
# ═══════════════════════════════════════════════════════════════


def compute_price_position_risk(close: pd.Series, window: int = 60) -> pd.Series:
    low = close.rolling(window, min_periods=20).min()
    high = close.rolling(window, min_periods=20).max()
    return (1.0 - (close - low) / (high - low + 1e-10)).clip(0, 1)


def compute_volatility_z_risk(
    close: pd.Series, sw: int = 5, lw: int = 20, nw: int = 120
) -> pd.Series:
    ret = np.log(close / close.shift(1))
    sv = ret.rolling(sw, min_periods=3).std() * np.sqrt(250)
    lv = ret.rolling(lw, min_periods=10).std() * np.sqrt(250)
    vr = sv / (lv + 1e-10)
    mu = vr.rolling(nw, min_periods=60).mean()
    sigma = vr.rolling(nw, min_periods=60).std(ddof=0)
    z = ((vr - mu) / (sigma + 1e-10)).clip(-3, 3)
    return (0.3 + 0.2 * z).clip(0, 1)


def compute_momentum_z_risk(
    close: pd.Series, sw: int = 5, lw: int = 20, nw: int = 120
) -> pd.Series:
    sr = close.pct_change(sw)
    lr = close.pct_change(lw)
    mdr = (-(sr - lr)).clip(0.0, None)
    mu = mdr.rolling(nw, min_periods=60).mean()
    sigma = mdr.rolling(nw, min_periods=60).std(ddof=0)
    z = ((mdr - mu) / (sigma + 1e-10)).clip(-3, 3)
    return (0.3 + 0.2 * z).clip(0, 1)


def compute_v61_composite(hs300_close: pd.Series) -> pd.DataFrame:
    """Compute v6.1 composite risk signal (continuous, 0-1)."""
    pos_r = compute_price_position_risk(hs300_close, SW["pos"])
    vol_r = compute_volatility_z_risk(hs300_close, SW["vs"], SW["vl"], SW["norm"])
    mom_r = compute_momentum_z_risk(hs300_close, SW["ms"], SW["ml"], SW["norm"])
    composite = SP["w_pos"] * pos_r + SP["w_vol"] * vol_r + SP["w_mom"] * mom_r
    return pd.DataFrame(
        {
            "price_pos_risk": pos_r,
            "vol_ratio_risk": vol_r,
            "mom_decay_risk": mom_r,
            "composite_risk": composite.clip(0, 1),
        }
    )


def calibrate_v61_thresholds(signal_df: pd.DataFrame) -> tuple[float, float]:
    c = signal_df["composite_risk"].dropna().values
    if len(c) < 60:
        return 0.30, 0.60
    return float(np.percentile(c, RO_PCT_LOW)), float(np.percentile(c, RO_PCT_HIGH))


def apply_v61_overlay(
    base_nav: pd.Series, composite: pd.Series, ex_low: float, ex_high: float
) -> pd.Series:
    """Apply v6.1 regime overlay with calibrated thresholds."""
    dates = base_nav.index.tolist()
    base_returns = base_nav.pct_change().fillna(0)
    sig_dates = composite.index.tolist()

    # Compute exposure
    exp = pd.Series(1.0, index=composite.index)
    low_mask = composite <= ex_low
    exp[low_mask] = 1.0
    high_mask = composite >= ex_high
    exp[high_mask] = MIN_EX
    mid_mask = ~low_mask & ~high_mask
    exp[mid_mask] = 1.0 - (1.0 - MIN_EX) * (composite[mid_mask] - ex_low) / (
        ex_high - ex_low + 1e-10
    )
    emergency = max(ex_high * 1.1, ex_high + 0.10)

    overlay_nav = pd.Series(1.0, index=dates)
    rebal_counter = 0
    last_rebal_exposure = 1.0

    for i, today in enumerate(dates):
        if i == 0:
            continue

        # Find most recent signal
        sidx = None
        for sd in reversed(sig_dates):
            if sd <= today:
                sidx = sd
                break

        if sidx is None:
            e = 1.0
        else:
            e = float(exp.loc[sidx])

        # Emergency
        if sidx is not None and composite.loc[sidx] >= emergency:
            e = MIN_EX

        daily_ret = float(base_returns.iloc[i])
        effective_ret = e * daily_ret

        rebal_counter += 1
        apply_cost = False
        if rebal_counter >= REGIME_FREQ:
            rebal_counter = 0
            if abs(e - last_rebal_exposure) > 0.01:
                apply_cost = True
                last_rebal_exposure = e

        if apply_cost:
            effective_ret -= REGIME_COST

        overlay_nav.iloc[i] = overlay_nav.iloc[i - 1] * (1 + effective_ret)

    return overlay_nav


# ═══════════════════════════════════════════════════════════════
# New: Apply discrete regime overlay (3-day rebalance)
# ═══════════════════════════════════════════════════════════════


def apply_discrete_overlay(base_nav: pd.Series, exposures: pd.Series) -> pd.Series:
    """Apply discrete regime overlay with cost on state changes.

    Args:
        base_nav: PureAlpha daily NAV
        exposures: Target exposure per day (from Layer 1 or Layer 2+1)

    Returns:
        Overlay NAV with costs applied on regime switches
    """
    dates = base_nav.index.tolist()
    base_returns = base_nav.pct_change().fillna(0)
    exp_dates = exposures.index.tolist()

    overlay_nav = pd.Series(1.0, index=dates)
    rebal_counter = 0
    current_exposure = 1.0
    last_rebal_exposure = 1.0

    for i, today in enumerate(dates):
        if i == 0:
            continue

        # Get today's target exposure (most recent value)
        target_exp = 1.0
        for ed in reversed(exp_dates):
            if ed <= today:
                target_exp = float(exposures.loc[ed])
                break

        daily_ret = float(base_returns.iloc[i])
        effective_ret = target_exp * daily_ret

        # Cost: apply on regime state changes at rebalance frequency
        rebal_counter += 1
        apply_cost = False
        if rebal_counter >= REGIME_FREQ:
            rebal_counter = 0
            if abs(target_exp - last_rebal_exposure) > 0.01:
                apply_cost = True
                last_rebal_exposure = target_exp

        if apply_cost:
            effective_ret -= REGIME_COST

        overlay_nav.iloc[i] = overlay_nav.iloc[i - 1] * (1 + effective_ret)
        current_exposure = target_exp

    return overlay_nav


# ═══════════════════════════════════════════════════════════════
# PureAlpha Backtest
# ═══════════════════════════════════════════════════════════════


def compute_alpha_scores(stock_close, volume, valuation, config) -> pd.DataFrame:
    """PureAlpha: multi-factor scoring (7 factors, same as v6.1).

    Factors:
      - quality (25%): low PE + high DV + low PEG
      - value_multi (20%): low PB + low PE + low PS
      - turnover_mom (15%): 20d turnover increase
      - mom20 (15%): 20-day momentum
      - short_rev_5d (10%): 5-day reversal
      - lowvol_20d (10%): low 20-day vol
      - size (5%): small cap
    """
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "quality":
            val_s = pd.DataFrame(
                0.0, index=stock_close.index, columns=stock_close.columns
            )
            nc = 0
            if valuation and "pe_ratio" in valuation:
                val_s += (
                    1.0 / (valuation["pe_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.4
                nc += 0.4
            if valuation and "dv_ratio" in valuation:
                val_s += (
                    valuation["dv_ratio"].fillna(0).rank(axis=1, pct=True).fillna(0)
                    * 0.3
                )
                nc += 0.3
            if valuation and "peg_ratio" in valuation:
                val_s += (
                    1.0 / (valuation["peg_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.3
                nc += 0.3
            result[factor] = val_s / max(nc, 0.01)
        elif factor == "value_multi":
            val_s = pd.DataFrame(
                0.0, index=stock_close.index, columns=stock_close.columns
            )
            nc = 0
            if valuation:
                for col, w in [
                    ("pb_ratio", 0.35),
                    ("pe_ratio", 0.35),
                    ("ps_ratio", 0.30),
                ]:
                    if col in valuation:
                        val_s += (
                            1.0 / (valuation[col].replace(0, np.nan).abs() + 1e-10)
                        ).rank(axis=1, pct=True).fillna(0) * w
                        nc += w
            result[factor] = val_s / max(nc, 0.01)
        elif factor == "turnover_mom":
            if valuation and "turnover_ratio" in valuation:
                result[factor] = (
                    valuation["turnover_ratio"] / valuation["turnover_ratio"].shift(20)
                    - 1
                ).clip(-5, 10)
            else:
                continue
        elif factor == "short_rev_5d":
            result[factor] = -(stock_close / stock_close.shift(5) - 1)
        elif factor == "size":
            if valuation and "market_cap" in valuation:
                result[factor] = 1.0 / (
                    valuation["market_cap"].abs().replace(0, np.nan) + 1e-10
                )
            else:
                continue
        elif factor == "mom20":
            result[factor] = (stock_close / stock_close.shift(20) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            result[factor] = np.log(stock_close / stock_close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
        elif factor == "lowvol_60d":
            result[factor] = np.log(stock_close / stock_close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
        elif factor == "pb_inv":
            if valuation and "pb_ratio" in valuation:
                result[factor] = 1.0 / (
                    valuation["pb_ratio"].replace(0, np.nan).abs() + 1e-10
                )
            else:
                continue
        else:
            continue

    score = pd.DataFrame(0.0, index=stock_close.index, columns=stock_close.columns)
    for factor, w in config.items():
        if factor in result:
            fv = result[factor]
            if factor in ("lowvol_20d", "lowvol_60d"):
                score += (1 - fv.rank(axis=1, pct=True, ascending=True).fillna(0)) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score


def run_purealpha(stock_close, pit_lookup, alpha_scores, top_n=20):
    """Monthly rebalanced PureAlpha backtest."""
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos: list[tuple[str, float]] = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]

        # Daily return
        if pos:
            dr = 0.0
            for item, w in pos:
                if (
                    item in stock_close.columns
                    and today in stock_close.index
                    and yd in stock_close.index
                ):
                    pr = stock_close.loc[today, item] / stock_close.loc[yd, item] - 1
                    dr += w * pr if np.isfinite(pr) else 0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Rebalance at month end
        if today in rebal:
            hs300 = get_pit_stocks(yd, pit_lookup, set(stock_close.columns))
            valid = sorted(hs300 & set(stock_close.columns) & set(alpha_scores.columns))
            if len(valid) >= 5:
                ts = alpha_scores.loc[yd, valid].dropna()
                if len(ts) > 0:
                    top = ts.sort_values(ascending=False).head(top_n).index.tolist()
                    if pos:
                        nav.iloc[i] *= 1 - STOCK_COST
                    pos = [(s, 1.0 / len(top)) for s in top]
                else:
                    pos = []
            else:
                pos = []

    return nav


# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute performance metrics from NAV series."""
    if len(nav) < 5:
        return {}
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {}

    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0

    monthly = (1 + rets).resample("ME").prod() - 1
    mw = float((monthly > 0).mean())

    r = {
        "ann_ret": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(mw, 4),
    }

    if bench is not None:
        br = bench.pct_change().dropna()
        ix = rets.index.intersection(br.index)
        ex = rets.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        r["ir"] = round(ir, 4)
        r["bench_ann"] = round(
            (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(br)) - 1, 4
        )

    return r


# ═══════════════════════════════════════════════════════════════
# Main Walkforward
# ═══════════════════════════════════════════════════════════════


def main():
    print("=" * 80)
    print("  WALK-FORWARD v7 — PREDICTION-FIRST HYBRID STRATEGY")
    print("=" * 80)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    print("  Strategies: PureAlpha, PA+RO_v61, PA+Crash, PA+Regime, PA+Hybrid")
    print(
        f"  Layer 2 (Crash): {CRASH_CONSECUTIVE_DAYS}+d adv<{CRASH_ADV_THRESHOLD} → {CRASH_EXPOSURE}"
    )
    print("  Layer 1 (Regime): 3-state based on breadth+vol")
    print("  Layer 2+1: Crash overrides regime")
    print()

    # ── Step 1: Load Data ──
    print("[1/6] Loading data...")
    hs300_close_full = load_hs300()
    pit_lookup, hs300_syms = load_pit_lookup()
    stock_close_full, stock_val_full = load_stock_data(hs300_syms, DATA_START, DATA_END)
    breadth_full = load_breadth()
    print(f"  HS300: {len(hs300_close_full)} trading days")
    print(f"  Stocks: {stock_close_full.shape}")
    print(f"  PIT: {len(hs300_syms)} symbols")
    print(f"  Breadth: {len(breadth_full)} days")

    # ── Step 2: Pre-compute v6.1 composite risk ──
    print("\n[2/6] Computing v6.1 composite risk signal...")
    v61_signals = compute_v61_composite(hs300_close_full)
    print(f"  Composite risk: median={v61_signals['composite_risk'].median():.3f}")

    # ── Step 3: Pre-compute Layer 2+1 exposures ──
    print("\n[3/6] Computing new regime exposures...")
    crash_exp_full = compute_crash_exposures(breadth_full)
    regime_exp_full = compute_regime_exposures(
        breadth_full, hs300_close_full.pct_change().fillna(0)
    )
    hybrid_exp_full = compute_hybrid_exposures(breadth_full, hs300_close_full)

    crash_days = int((crash_exp_full < 1.0).sum())
    regime_changes = int((regime_exp_full.diff().abs() > 0.01).sum())
    hybrid_changes = int((hybrid_exp_full.diff().abs() > 0.01).sum())
    print(
        f"  Crash protection active: {crash_days}/{len(crash_exp_full)} days ({crash_days / len(crash_exp_full) * 100:.1f}%)"
    )
    print(f"  Regime state changes: {regime_changes}")
    print(f"  Hybrid state changes: {hybrid_changes}")

    # ── Step 4: Pre-compute Alpha scores ──
    print("\n[4/6] Computing PureAlpha scores...")
    alpha_config = {
        "quality": 0.25,
        "value_multi": 0.20,
        "turnover_mom": 0.15,
        "mom20": 0.15,
        "short_rev_5d": 0.10,
        "lowvol_20d": 0.10,
        "size": 0.05,
    }
    alpha_scores_full = compute_alpha_scores(
        stock_close_full, None, stock_val_full, alpha_config
    )
    print(f"  Alpha scores: {alpha_scores_full.shape}")

    # ── Step 5: Walkforward ──
    print("\n[5/6] Running 8-window walkforward...")
    strategies = ["PureAlpha", "PA+RO_v61", "PA+Crash", "PA+Regime", "PA+Hybrid"]
    all_navs: dict[str, pd.Series] = {}
    all_results: dict[str, dict] = {}
    regime_stats: dict[str, dict] = {}  # Per-window regime diagnostics

    for wi, win in enumerate(WINDOWS):
        ts, te = win["train"]
        vs, ve = win["test"]
        wn = win["name"]
        print(f"\n  [{wi + 1}/8] {wn} ({ts}→{te} | {vs}→{ve})")

        # Slice data
        sc_tr = stock_close_full.loc[ts:te]
        sc_te = stock_close_full.loc[vs:ve]
        sv_tr = {k: v.loc[ts:te] for k, v in stock_val_full.items()}
        sv_te = {k: v.loc[vs:ve] for k, v in stock_val_full.items()}
        hsc_tr = hs300_close_full.loc[ts:te]
        hsc_te = hs300_close_full.loc[vs:ve]
        as_tr = alpha_scores_full.loc[ts:te]
        as_te = alpha_scores_full.loc[vs:ve]

        # ── PureAlpha (baseline) ──
        pa_is = run_purealpha(sc_tr, pit_lookup, as_tr, BROAD_TOP_N)
        pa_oos = run_purealpha(sc_te, pit_lookup, as_te, BROAD_TOP_N)
        m_is = compute_metrics(pa_is, hsc_tr)
        m_oos = compute_metrics(pa_oos, hsc_te)
        all_results[f"{wn}_PureAlpha_IS"] = m_is
        all_results[f"{wn}_PureAlpha_OOS"] = m_oos
        all_navs[f"{wn}_PureAlpha_OOS"] = pa_oos
        print(
            f"    PA  IS: Sharpe={m_is.get('sharpe', 0):.3f}  "
            f"OOS: Sharpe={m_oos.get('sharpe', 0):.3f}"
        )

        # ── PA+RO v6.1 (comparison) ──
        v61_tr = v61_signals.loc[ts:te]
        v61_te = v61_signals.loc[vs:ve]
        ex_low, ex_high = calibrate_v61_thresholds(v61_tr)
        ro_v61_is = apply_v61_overlay(pa_is, v61_tr["composite_risk"], ex_low, ex_high)
        ro_v61_oos = apply_v61_overlay(
            pa_oos, v61_te["composite_risk"], ex_low, ex_high
        )
        m_ro = compute_metrics(ro_v61_oos, hsc_te)
        all_results[f"{wn}_PA+RO_v61_OOS"] = m_ro
        all_navs[f"{wn}_PA+RO_v61_OOS"] = ro_v61_oos
        print(
            f"    RO61 OOS: Sharpe={m_ro.get('sharpe', 0):.3f}  "
            f"AnnRet={m_ro.get('ann_ret', 0) * 100:+.1f}%"
        )

        # ── PA+Crash (Layer 2 only) ──
        crash_exp_te = crash_exp_full.loc[vs:ve]
        nav_crash = apply_discrete_overlay(pa_oos, crash_exp_te)
        m_crash = compute_metrics(nav_crash, hsc_te)
        all_results[f"{wn}_PA+Crash_OOS"] = m_crash
        all_navs[f"{wn}_PA+Crash_OOS"] = nav_crash
        crash_trigger_days = int((crash_exp_te < 1.0).sum())
        print(
            f"    Crash OOS: Sharpe={m_crash.get('sharpe', 0):.3f}  "
            f"AnnRet={m_crash.get('ann_ret', 0) * 100:+.1f}%  "
            f"triggers={crash_trigger_days}d"
        )

        # ── PA+Regime (Layer 1 only) ──
        regime_exp_te = regime_exp_full.loc[vs:ve]
        nav_regime = apply_discrete_overlay(pa_oos, regime_exp_te)
        m_regime = compute_metrics(nav_regime, hsc_te)
        all_results[f"{wn}_PA+Regime_OOS"] = m_regime
        all_navs[f"{wn}_PA+Regime_OOS"] = nav_regime
        off_days = int((regime_exp_te >= REGIME_EXP_OFFENSIVE).sum())
        def_days = int((regime_exp_te <= REGIME_EXP_DEFENSIVE).sum())
        print(
            f"    Regm OOS: Sharpe={m_regime.get('sharpe', 0):.3f}  "
            f"AnnRet={m_regime.get('ann_ret', 0) * 100:+.1f}%  "
            f"off={off_days}d def={def_days}d"
        )

        # ── PA+Hybrid (Layer 2+1) ──
        hybrid_exp_te = hybrid_exp_full.loc[vs:ve]
        nav_hybrid = apply_discrete_overlay(pa_oos, hybrid_exp_te)
        m_hybrid = compute_metrics(nav_hybrid, hsc_te)
        all_results[f"{wn}_PA+Hybrid_OOS"] = m_hybrid
        all_navs[f"{wn}_PA+Hybrid_OOS"] = nav_hybrid
        print(
            f"    Hybr OOS: Sharpe={m_hybrid.get('sharpe', 0):.3f}  "
            f"AnnRet={m_hybrid.get('ann_ret', 0) * 100:+.1f}%"
        )

        # Regime diagnostics
        n_off = int((hybrid_exp_te >= REGIME_EXP_OFFENSIVE).sum())
        n_def = int((hybrid_exp_te <= REGIME_EXP_DEFENSIVE).sum())
        n_crash = int((hybrid_exp_te <= CRASH_EXPOSURE).sum())
        regime_stats[wn] = {
            "offensive_days": n_off,
            "defensive_days": n_def,
            "crash_days": n_crash,
            "total_days": len(hybrid_exp_te),
        }

    # ── Step 6: Aggregate ──
    print("\n[6/6] Aggregating results...")
    aggregate = {}
    for label in strategies:
        oos_shs, oos_anns, oos_cals = [], [], []
        oos_vols, total = [], 0
        for win in WINDOWS:
            oosk = f"{win['name']}_{label}_OOS"
            if oosk in all_results:
                m = all_results[oosk]
                oos_shs.append(m.get("sharpe", 0))
                oos_anns.append(m.get("ann_ret", 0))
                oos_cals.append(m.get("calmar", 0))
                oos_vols.append(m.get("ann_vol", 0))
                total += 1
        if total > 0:
            pw = sum(1 for s in oos_shs if s > 0)
            aggregate[label] = {
                "n_windows": total,
                "avg_oos_sharpe": round(float(np.mean(oos_shs)), 4),
                "std_oos_sharpe": round(float(np.std(oos_shs)), 4),
                "min_oos_sharpe": round(float(min(oos_shs)), 4),
                "max_oos_sharpe": round(float(max(oos_shs)), 4),
                "avg_oos_annret": round(float(np.mean(oos_anns)), 4),
                "avg_oos_vol": round(float(np.mean(oos_vols)), 4),
                "avg_oos_calmar": round(float(np.mean(oos_cals)), 4),
                "oos_sharpe_win_rate": round(pw / total, 3),
                "per_window_sharpes": {
                    w["name"]: all_results.get(f"{w['name']}_{label}_OOS", {}).get(
                        "sharpe", 0
                    )
                    for w in WINDOWS
                },
            }

    # ── Report ──
    print("\n" + "=" * 130)
    print("WALK-FORWARD v7 — PREDICTION-FIRST HYBRID RESULTS")
    print("=" * 130)

    print(
        f"\n{'Strategy':<20} {'AvgShp':>8} {'StdShp':>8} {'MinShp':>8} "
        f"{'MaxShp':>8} {'AnnRet%':>8} {'Vol%':>8} {'Calmar':>8} {'Win%':>6}"
    )
    print("-" * 84)
    for label in strategies:
        if label not in aggregate:
            continue
        a = aggregate[label]
        print(
            f"{label:<20} {a['avg_oos_sharpe']:>+7.3f}  "
            f"{a['std_oos_sharpe']:>6.3f}  {a['min_oos_sharpe']:>+6.3f}  "
            f"{a['max_oos_sharpe']:>+6.3f}  "
            f"{a['avg_oos_annret'] * 100:>+6.1f}%  "
            f"{a['avg_oos_vol'] * 100:>5.1f}%  "
            f"{a['avg_oos_calmar']:>7.3f}  "
            f"{a['oos_sharpe_win_rate']:>5.0%}"
        )

    print(f"\n{'─' * 130}")
    print(f"{'Per-Window OOS Sharpe':^130}")
    print(f"{'─' * 130}")
    hdr = f"{'Window':<16}"
    for w in WINDOWS:
        hdr += f" {w['name']:>14}"
    print(hdr)
    print("-" * 130)
    for label in strategies:
        if label not in aggregate:
            continue
        row = f"{label:<16}"
        for win in WINDOWS:
            shp = aggregate[label]["per_window_sharpes"].get(win["name"], 0)
            row += f" {shp:>+13.3f}"
        print(row)

    # ── Best strategy analysis ──
    print(f"\n{'─' * 130}")
    print(f"{'Best Strategy Analysis':^130}")
    print(f"{'─' * 130}")

    # Find best strategy by avg Sharpe
    best_label = max(aggregate, key=lambda k: aggregate[k]["avg_oos_sharpe"])
    best = aggregate[best_label]
    print(f"\n  Best strategy (avg Sharpe): {best_label}")
    print(
        f"    Avg OOS Sharpe: {best['avg_oos_sharpe']:.3f} (std: {best['std_oos_sharpe']:.3f})"
    )
    print(
        f"    Ann Ret: {best['avg_oos_annret'] * 100:+.1f}%  Vol: {best['avg_oos_vol'] * 100:.1f}%"
    )
    print(
        f"    Calmar: {best['avg_oos_calmar']:.3f}  Win Rate: {best['oos_sharpe_win_rate']:.0%}"
    )

    # Find best combined (highest Sharpe - lowest std)
    scores = {
        k: v["avg_oos_sharpe"] - v["std_oos_sharpe"] * 0.5 for k, v in aggregate.items()
    }
    best_risk_adj = max(scores, key=scores.get)
    print(f"\n  Best risk-adjusted (Sharpe - 0.5*Std): {best_risk_adj}")
    print(f"    Score: {scores[best_risk_adj]:.3f}")

    # ── Save results ──
    result = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_strategies": len(strategies),
            "layer2_crash": {
                "adv_threshold": CRASH_ADV_THRESHOLD,
                "consecutive_days": CRASH_CONSECUTIVE_DAYS,
                "crash_exposure": CRASH_EXPOSURE,
                "reentry_adv": CRASH_REENTRY_ADV,
            },
            "layer1_regime": {
                "states": "offensive/neutral/defensive",
                "adv_offensive": REGIME_ADV_OFFENSIVE,
                "adv_defensive": REGIME_ADV_DEFENSIVE,
                "rebalance_freq": REGIME_FREQ,
            },
            "costs": {
                "stock_bps": int(STOCK_COST * 10000),
                "regime_bps": int(REGIME_COST * 10000),
            },
        },
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "aggregate": aggregate,
        "regime_stats": regime_stats,
        "best_strategy": {
            "name": best_label,
            "avg_sharpe": best["avg_oos_sharpe"],
            "std_sharpe": best["std_oos_sharpe"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(result, open(OUT / "result.json", "w"), indent=2, default=str)

    # Save NAVs
    nav_out = OUT / "navs"
    nav_out.mkdir(exist_ok=True)
    for name, nav in all_navs.items():
        nav.to_csv(nav_out / f"{name}.csv")

    print(f"\nTotal time: {result['elapsed_s']:.0f}s")
    print(f"Saved: {OUT}")
    print("Done.")
    return result


if __name__ == "__main__":
    r = main()
    if not r:
        print("FAILED.")
        sys.exit(1)
