#!/usr/bin/env python3
"""
Walk-Forward v6 — Regime Overlay on PureAlpha + Beta Strategies.

Building on v5: regime transition detection → continuous exposure modulation.

Signal principle (validated by phase4_fusion + transition_predictor):
  - Don't predict regime state (can't beat persistence)
  - Detect transition moments using multi-signal fusion
  - Apply continuous exposure modulation (not binary)

Signals (all from CSI300):
  1. Price position (60-day range) — validated 2026-07-03 phase4
  2. Volatility ratio (5d/20d vol) — instability spike detection
  3. Momentum decay (5d ret - 20d ret) — trend deceleration detection

Strategies:
  Control:
    PureAlpha (v5 replication)
    BA_risk_mom_dom (v5 replication)
  Experimental:
    PureAlpha + RegimeOverlay (3d rebalance for exposure, monthly for stocks)
    BA_risk_mom_dom + RegimeOverlay
    BA_r2_20d_alone + RegimeOverlay

Output: result.json with per-window + aggregate metrics.
"""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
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

COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0005
STAMP = 0.0005
ETF_COST = COMM * 2 + SLIP_E * 2
STOCK_COST = COMM * 2 + SLIP_S * 2 + STAMP
REGIME_COST = ETF_COST * 0.5  # Half of ETF round-trip for exposure adjustment
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20

# Regime overlay params
SP = {"w_pos": 0.40, "w_vol": 0.30, "w_mom": 0.30}
SW = {"pos": 60, "vs": 5, "vl": 20, "ms": 5, "ml": 20}
EX_LOW = 0.30
EX_HIGH = 0.60
MIN_EX = 0.30
RO_FREQ = 3  # Regime rebalance frequency (days)
EMERGENCY = 0.70  # Emergency threshold: skip interval, cut now

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/walkforward_v6_regime_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

# ── ETF universe (+ HS300, industry maps) ──
ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}
ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}
FIXED_INCOME = {"511010.SH", "511220.SH", "511880.SH"}

# ═══════════════════════════════════════════════════════════════
# Regime Transition Signals
# ═══════════════════════════════════════════════════════════════


def compute_price_position_risk(close: pd.Series, window: int = 60) -> pd.Series:
    """Price position → risk. Low position = high crash risk.
    0 = at 60d high (safe), 1 = at 60d low (danger)."""
    low = close.rolling(window, min_periods=20).min()
    high = close.rolling(window, min_periods=20).max()
    pos = (close - low) / (high - low + 1e-10)
    return (1.0 - pos).clip(0, 1)


def compute_vol_ratio_risk(
    close: pd.Series, short_w: int = 5, long_w: int = 20
) -> pd.Series:
    """Vol ratio → risk. High ratio = instability = risk.
    Normalized to [0,1], capped at 3x ratio = 1.0."""
    ret = np.log(close / close.shift(1))
    short_v = ret.rolling(short_w, min_periods=3).std()
    long_v = ret.rolling(long_w, min_periods=10).std()
    ratio = short_v / (long_v + 1e-10)
    return ratio.clip(0, 3) / 3.0


def compute_mom_decay_risk(
    close: pd.Series, short_w: int = 5, long_w: int = 20
) -> pd.Series:
    """Momentum decay → risk. Negative decay = deceleration = risk.
    short_ret - long_ret: positive = accelerating, negative = decelerating.
    Normalized to [0,1]."""
    s_ret = close.pct_change(short_w)
    l_ret = close.pct_change(long_w)
    decay = s_ret - l_ret
    # Decay < 0 = momentum slowing = risk
    risk = (-decay).clip(0, None)
    m = risk.max()
    return risk / m if m > 1e-10 else pd.Series(0.0, index=close.index)


def compute_composite_risk(hs300_close: pd.Series) -> pd.DataFrame:
    """Compute all regime signals + composite + exposure from CSI300 close."""
    pos_r = compute_price_position_risk(hs300_close, SW["pos"])
    vol_r = compute_vol_ratio_risk(hs300_close, SW["vs"], SW["vl"])
    mom_r = compute_mom_decay_risk(hs300_close, SW["ms"], SW["ml"])
    composite = SP["w_pos"] * pos_r + SP["w_vol"] * vol_r + SP["w_mom"] * mom_r

    # Exposure: continuous modulation
    exp = pd.Series(1.0, index=composite.index)
    # Below EX_LOW: full exposure (1.0)
    low_mask = composite <= EX_LOW
    exp[low_mask] = 1.0
    # Above EX_HIGH: minimum exposure
    high_mask = composite >= EX_HIGH
    exp[high_mask] = MIN_EX
    # In between: linear interpolation
    mid_mask = ~low_mask & ~high_mask
    exp[mid_mask] = 1.0 - (1.0 - MIN_EX) * (composite[mid_mask] - EX_LOW) / (
        EX_HIGH - EX_LOW
    )

    return pd.DataFrame(
        {
            "price_pos_risk": pos_r,
            "vol_ratio_risk": vol_r,
            "mom_decay_risk": mom_r,
            "composite_risk": composite,
            "exposure": exp,
        }
    )


# ═══════════════════════════════════════════════════════════════
# Factor Computation (reused from v5)
# ═══════════════════════════════════════════════════════════════


def _risk_mom(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return (np.exp(s * 250) - 1) * r2
    except:
        return np.nan


def _r2(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        return 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    except:
        return np.nan


def _volume_ratio(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr: np.ndarray) -> float:
    if len(arr) < 15:
        return np.nan
    d = np.diff(arr)
    g = np.maximum(d, 0)
    l = -np.minimum(d, 0)
    ag = np.mean(g[-14:])
    al = np.mean(l[-14:])
    return 100.0 - 100.0 / (1.0 + ag / al) if al > 0 else 100.0


BETA_CONFIGS: OrderedDict[str, OrderedDict] = OrderedDict(
    [
        (
            "risk_mom_dom",
            OrderedDict(
                [("risk_mom20", 0.50), ("rel_strength", 0.25), ("r2_20d", 0.25)]
            ),
        ),
        ("r2_20d_alone", OrderedDict([("r2_20d", 1.0)])),
    ]
)


def compute_beta_scores(close, volume, config, hs300_close=None):
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif factor == "mom20":
            fv = (close / close.shift(20) - 1).clip(-1, 10)
        elif factor == "mom60":
            fv = (close / close.shift(60) - 1).clip(-1, 10)
        elif factor == "mom10":
            fv = (close / close.shift(10) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            vol = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "lowvol_60d":
            vol = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "r2_20d":
            fv = close.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif factor == "volume_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_volume_ratio, raw=True)
            else:
                continue
        elif factor == "rsi_14":
            fv = close.rolling(20, min_periods=16).apply(_rsi, raw=True)
            fv = (fv - 50) / 50
        elif factor == "rel_strength":
            if hs300_close is not None:
                fv = (close / close.shift(20) - 1).sub(
                    hs300_close / hs300_close.shift(20) - 1, axis=0
                )
            else:
                continue
        else:
            continue
        if factor in ("lowvol_20d", "lowvol_60d"):
            result[factor] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[factor] = fv.rank(axis=1, pct=True).fillna(0)
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score


def compute_alpha_scores(close, volume, valuation, config):
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "quality":
            val_s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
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
            val_s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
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
            result[factor] = -(close / close.shift(5) - 1)
        elif factor == "size":
            if valuation and "market_cap" in valuation:
                result[factor] = 1.0 / (
                    valuation["market_cap"].abs().replace(0, np.nan) + 1e-10
                )
            else:
                continue
        elif factor == "mom20":
            result[factor] = (close / close.shift(20) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            result[factor] = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
        elif factor == "lowvol_60d":
            result[factor] = np.log(close / close.shift(1)).rolling(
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
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            fv = result[factor]
            if factor in ("lowvol_20d", "lowvol_60d"):
                score += (1 - fv.rank(axis=1, pct=True, ascending=True).fillna(0)) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score


# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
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
    yr = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            yr[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    r["year_ret"] = yr
    return r


# ═══════════════════════════════════════════════════════════════
# PIT Helpers
# ═══════════════════════════════════════════════════════════════


def build_pit_lookup(pit_df: pd.DataFrame) -> dict:
    lu = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        lu[dt] = set(pit_df[pit_df["trade_date"] == dt]["symbol"].str.upper().tolist())
    return lu


def get_pit_stocks(dt, pit_lookup, close_cols):
    if pit_lookup is None:
        return close_cols
    dt = pd.Timestamp(dt)
    avail = sorted(k for k in pit_lookup if k <= dt)
    return pit_lookup[avail[-1]] & close_cols if avail else close_cols


# ═══════════════════════════════════════════════════════════════
# Backtest Engines (v5 style + regime overlay support)
# ═══════════════════════════════════════════════════════════════


def run_alpha_backtest(stock_close, pit_lookup, alpha_scores, top_n=20):
    """Pure Alpha backtest (same as v5). Returns daily NAV Series."""
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]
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
        if today in rebal:
            hs300 = get_pit_stocks(yd, pit_lookup, set(stock_close.columns))
            valid = sorted(hs300 & set(stock_close.columns) & set(alpha_scores.columns))
            if len(valid) >= 5:
                ts = alpha_scores.loc[yd, valid].dropna()
                if len(ts) > 0:
                    top = ts.sort_values(ascending=False).head(top_n).index.tolist()
                    if pos:
                        nav.iloc[i] *= 1 - STOCK_COST
                    pos = [(s, 1 / len(top)) for s in top]
                else:
                    pos = []
            else:
                pos = []
    return nav


def run_beta_backtest(etf_close, beta_scores):
    """Pure Beta backtest (same as v5). Returns daily NAV Series."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]
        if pos:
            dr = 0.0
            for item, w in pos:
                if today in etf_close.index and yd in etf_close.index:
                    pr = etf_close.loc[today, item] / etf_close.loc[yd, item] - 1
                    dr += w * pr if np.isfinite(pr) else 0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal:
            top = (
                beta_scores.loc[yd]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            if top:
                if pos:
                    nav.iloc[i] *= 1 - ETF_COST
                pos = [(e, 1 / len(top)) for e in top]
    return nav


def run_ba_backtest(etf_close, stock_close, pit_lookup, beta_scores, alpha_scores):
    """Beta+Alpha backtest (same as v5). Returns daily NAV Series."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]
        if pos:
            dr = 0.0
            for item, w in pos:
                if item in etf_close.columns:
                    if today in etf_close.index and yd in etf_close.index:
                        pr = etf_close.loc[today, item] / etf_close.loc[yd, item] - 1
                        dr += w * pr if np.isfinite(pr) else 0
                elif item in stock_close.columns:
                    if today in stock_close.index and yd in stock_close.index:
                        try:
                            pr = (
                                stock_close.loc[today, item] / stock_close.loc[yd, item]
                                - 1
                            )
                            dr += w * pr if np.isfinite(pr) else 0
                        except Exception:
                            pass
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal:
            etf_scores = beta_scores.loc[yd].dropna()
            top_etfs = (
                etf_scores.sort_values(ascending=False).head(BETA_TOP_N).index.tolist()
            )
            new_pos = []
            for e in top_etfs:
                ew = 1.0 / len(top_etfs)
                sectors = ETF2IND.get(e, [])
                if isinstance(sectors, str):
                    sectors = [sectors]
                if e in BROAD_ETFS or e in FIXED_INCOME or e not in ETF2IND:
                    new_pos.append((e, ew))
                else:
                    hs300 = get_pit_stocks(yd, pit_lookup, set(stock_close.columns))
                    valid = sorted(
                        hs300 & set(stock_close.columns) & set(alpha_scores.columns)
                    )
                    if len(valid) >= 5:
                        ts = alpha_scores.loc[yd, valid].dropna()
                        if len(ts) > 0:
                            top = (
                                ts.sort_values(ascending=False)
                                .head(ALPHA_TOP_N)
                                .index.tolist()
                            )
                            sw = ew / len(top)
                            for s in top:
                                new_pos.append((s, sw))
                        else:
                            new_pos.append((e, ew))
                    else:
                        new_pos.append((e, ew))
            if new_pos:
                if pos:
                    nav.iloc[i] *= 1 - STOCK_COST
                pos = new_pos
    return nav


# ═══════════════════════════════════════════════════════════════
# Regime Overlay Engine (NEW in v6)
# ═══════════════════════════════════════════════════════════════


def apply_regime_overlay(
    base_nav: pd.Series,
    regime_signal: pd.DataFrame,
    hs300_close: pd.Series | None = None,
) -> pd.Series:
    """Apply regime overlay to a base NAV by modulating daily exposure.

    The key insight: we apply the exposure modifier to the *excess* return
    over cash. On days when regime risk is high, we reduce exposure.
    On rebalance days, we pay a small cost for adjusting.

    This produces a new NAV with the regime overlay applied.
    """
    dates = base_nav.index.tolist()
    base_returns = base_nav.pct_change().fillna(0)

    # Build the exposure series for each day
    # We want: effective_return[t] = exposure[t] * base_return[t]
    # Where exposure[t] comes from the regime signal on date t-1 or same day

    # Merge regime signal dates with NAV dates
    signal_dates = regime_signal.index.tolist()

    overlay_nav = pd.Series(1.0, index=dates)

    # Track exposure changes for cost calculation
    prev_exposure = 1.0
    rebal_counter = 0
    last_rebal_exposure = 1.0
    cumulative_cost = 0.0

    for i, today in enumerate(dates):
        if i == 0:
            overlay_nav.iloc[0] = 1.0
            continue

        # Get signal value on or before today (use previous close)
        # Find the most recent signal date <= today
        signal_idx = signal_dates[0] if signal_dates[0] <= today else None
        for sd in reversed(signal_dates):
            if sd <= today:
                signal_idx = sd
                break

        if signal_idx is None:
            exposure = 1.0
        else:
            exposure = float(regime_signal.loc[signal_idx, "exposure"])

        # Emergency cut: if risk is extremely high, override to min exposure immediately
        if signal_idx is not None:
            risk = float(regime_signal.loc[signal_idx, "composite_risk"])
            if risk >= EMERGENCY:
                exposure = MIN_EX

        # Rebalance every RO_FREQ days (or on emergency)
        rebal_counter += 1
        apply_cost = False
        if rebal_counter >= RO_FREQ:
            rebal_counter = 0
            if abs(exposure - last_rebal_exposure) > 0.01:
                apply_cost = True
                last_rebal_exposure = exposure
        elif risk >= EMERGENCY:
            # Emergency rebalance
            if abs(exposure - last_rebal_exposure) > 0.01:
                apply_cost = True
                last_rebal_exposure = exposure

        # Apply exposure to base return
        daily_ret = float(base_returns.iloc[i])
        if hs300_close is not None and today in hs300_close.index:
            # Excess return over cash: exposure * daily_return
            # The unexposed portion earns 0% (cash)
            effective_ret = exposure * daily_ret
        else:
            effective_ret = exposure * daily_ret

        # Apply cost on rebalance
        if apply_cost:
            effective_ret -= REGIME_COST

        overlay_nav.iloc[i] = overlay_nav.iloc[i - 1] * (1 + effective_ret)
        if apply_cost:
            cumulative_cost += REGIME_COST

    return overlay_nav


# ═══════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════


def load_etf_data(start, end):
    cs = ", ".join(repr(c) for c in ETF_CODES)
    df = (
        C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True)
        WHERE etf_code IN ({cs}) AND date>='{start}' AND date<='{end}'
    """)
        .fetchdf()
        .drop_duplicates(["date", "symbol"])
    )
    close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    volume = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    print(f"  ETFs: {close.shape}")
    return close, volume


def load_stock_data(symbols, start, end):
    ss = ", ".join(repr(s.upper()) for s in symbols)
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{start}' AND date<='{end}'
    """).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    print(f"  Stocks close: {close.shape}")
    dfv = C.execute(f"""SELECT UPPER(symbol) AS symbol, date,
        pb_ratio,pe_ratio,ps_ratio,pcf_ratio,peg_ratio,dv_ratio,turnover_ratio,market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{start}' AND date<='{end}'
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
        valuation[col] = (
            dfv.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
    print(f"  Stocks val: {len(valuation)} panels")
    return close, valuation


def load_pit_and_industry():
    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    lu = build_pit_lookup(pit_df)
    syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
    print(f"  PIT: {len(lu)} snapshots, {len(syms)} unique symbols")
    return lu, syms


def slice_panel(p, ps, pe):
    return p.loc[ps:pe]


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════


def main():
    print("=" * 70)
    print("WALK-FORWARD v6 — Regime Overlay Strategies")
    print("=" * 70)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    print(
        "  Strategies: PureAlpha, PureAlpha+RO, BA_risk_mom_dom, BA_risk_mom_dom+RO, BA_r2_20d_alone, BA_r2_20d_alone+RO"
    )
    print(
        f"  Regime signals: price_pos({SP['w_pos']}) + vol_ratio({SP['w_vol']}) + mom_decay({SP['w_mom']})"
    )
    print(f"  Exposure: [{EX_LOW}, {EX_HIGH}] → [{1.0}, {MIN_EX}]")
    print(f"  Regime rebalance: every {RO_FREQ}d (emergency at {EMERGENCY})")
    print()

    # ── Step 1: Load Data ──
    print("[1/6] Loading data...")
    etf_close_full, etf_volume_full = load_etf_data(DATA_START, DATA_END)
    pit_lookup, hs300_syms = load_pit_and_industry()
    hs300_close_full = etf_close_full.get("510300.SH")
    stock_close_full, stock_val_full = load_stock_data(hs300_syms, DATA_START, DATA_END)
    print(f"  Total dates: {len(etf_close_full)}")

    # ── Step 2: Pre-compute Regime Signals ──
    print("\n[2/6] Computing regime transition signals...")
    regime_signals_full = compute_composite_risk(hs300_close_full)
    # Validate signal separation
    high_risk = regime_signals_full[regime_signals_full["composite_risk"] > EX_HIGH]
    low_risk = regime_signals_full[regime_signals_full["composite_risk"] <= EX_LOW]
    print(
        f"  High-risk days (exposure={MIN_EX}): {len(high_risk)} / {len(regime_signals_full)} ({100 * len(high_risk) / max(len(regime_signals_full), 1):.1f}%)"
    )
    print(
        f"  Low-risk days (exposure=1.0): {len(low_risk)} / {len(regime_signals_full)} ({100 * len(low_risk) / max(len(regime_signals_full), 1):.1f}%)"
    )
    hc = regime_signals_full["composite_risk"].corr(regime_signals_full["exposure"])
    print(f"  Risk-Exposure correlation: {hc:.3f}")

    # ── Step 3: Pre-compute Beta scores ──
    print("\n[3/6] Computing Beta factor scores...")
    beta_scores_all = {}
    for bname, bconfig in BETA_CONFIGS.items():
        score = compute_beta_scores(
            etf_close_full, etf_volume_full, bconfig, hs300_close_full
        )
        beta_scores_all[bname] = score
        print(f"  Beta {bname:16s}: {score.shape}")

    # ── Step 4: Pre-compute Alpha scores ──
    print("\n[4/6] Computing Alpha factor scores...")
    alpha_config = {
        "quality": 0.25,
        "value_multi": 0.20,
        "turnover_mom": 0.15,
        "mom20": 0.15,
        "short_rev_5d": 0.10,
        "lowvol_20d": 0.10,
        "size": 0.05,
    }
    alpha_scores = compute_alpha_scores(
        stock_close_full, None, stock_val_full, alpha_config
    )
    print(f"  Alpha: {alpha_scores.shape}")

    # ── Step 5: Run walk-forward windows ──
    print("\n[5/6] Running walk-forward windows...")
    S = [
        "PureAlpha",
        "PureAlpha+RO",
        "BA_risk_mom_dom",
        "BA_risk_mom_dom+RO",
        "BA_r2_20d_alone",
        "BA_r2_20d_alone+RO",
    ]
    all_results = {}

    for wi, win in enumerate(WINDOWS):
        wn = win["name"]
        ts, te = win["train"]
        vs, ve = win["test"]
        print(f"\n  [{wi + 1}/{len(WINDOWS)}] {wn}", end="")

        ef_tr = slice_panel(etf_close_full, ts, te)
        ef_te = slice_panel(etf_close_full, vs, ve)
        sc_tr = slice_panel(stock_close_full, ts, te)
        sc_te = slice_panel(stock_close_full, vs, ve)
        sv_tr = {k: slice_panel(v, ts, te) for k, v in stock_val_full.items()}
        sv_te = {k: slice_panel(v, vs, ve) for k, v in stock_val_full.items()}
        hsc_tr = slice_panel(hs300_close_full, ts, te)
        hsc_te = slice_panel(hs300_close_full, vs, ve)
        rs_tr = slice_panel(regime_signals_full, ts, te)
        rs_te = slice_panel(regime_signals_full, vs, ve)

        # ═══ PureAlpha (baseline) ═══
        nav_pa_is = run_alpha_backtest(
            sc_tr, pit_lookup, slice_panel(alpha_scores, ts, te), BROAD_TOP_N
        )
        all_results[f"{wn}_PureAlpha_IS"] = compute_metrics(nav_pa_is, hsc_tr)
        nav_pa_oos = run_alpha_backtest(
            sc_te, pit_lookup, slice_panel(alpha_scores, vs, ve), BROAD_TOP_N
        )
        m = compute_metrics(nav_pa_oos, hsc_te)
        all_results[f"{wn}_PureAlpha_OOS"] = m
        print(" PA", end="")

        # ═══ PureAlpha + RO ═══
        nav_ro_is = apply_regime_overlay(nav_pa_is, rs_tr, hsc_tr)
        all_results[f"{wn}_PureAlpha+RO_IS"] = compute_metrics(nav_ro_is, hsc_tr)
        nav_ro_oos = apply_regime_overlay(nav_pa_oos, rs_te, hsc_te)
        m = compute_metrics(nav_ro_oos, hsc_te)
        all_results[f"{wn}_PureAlpha+RO_OOS"] = m
        print(" RO", end="")

        # ═══ BA_risk_mom_dom (baseline) ═══
        bstr = slice_panel(beta_scores_all["risk_mom_dom"], ts, te)
        nav_ba_is = run_ba_backtest(
            ef_tr, sc_tr, pit_lookup, bstr, slice_panel(alpha_scores, ts, te)
        )
        all_results[f"{wn}_BA_risk_mom_dom_IS"] = compute_metrics(nav_ba_is, hsc_tr)
        bste = slice_panel(beta_scores_all["risk_mom_dom"], vs, ve)
        nav_ba_oos = run_ba_backtest(
            ef_te, sc_te, pit_lookup, bste, slice_panel(alpha_scores, vs, ve)
        )
        m = compute_metrics(nav_ba_oos, hsc_te)
        all_results[f"{wn}_BA_risk_mom_dom_OOS"] = m
        print(" BA", end="")

        # ═══ BA_risk_mom_dom + RO ═══
        nav_baro_is = apply_regime_overlay(nav_ba_is, rs_tr, hsc_tr)
        all_results[f"{wn}_BA_risk_mom_dom+RO_IS"] = compute_metrics(
            nav_baro_is, hsc_tr
        )
        nav_baro_oos = apply_regime_overlay(nav_ba_oos, rs_te, hsc_te)
        m = compute_metrics(nav_baro_oos, hsc_te)
        all_results[f"{wn}_BA_risk_mom_dom+RO_OOS"] = m
        print(" BR", end="")

        # ═══ BA_r2_20d_alone (baseline) ═══
        bstr2 = slice_panel(beta_scores_all["r2_20d_alone"], ts, te)
        nav_ba2_is = run_ba_backtest(
            ef_tr, sc_tr, pit_lookup, bstr2, slice_panel(alpha_scores, ts, te)
        )
        all_results[f"{wn}_BA_r2_20d_alone_IS"] = compute_metrics(nav_ba2_is, hsc_tr)
        bste2 = slice_panel(beta_scores_all["r2_20d_alone"], vs, ve)
        nav_ba2_oos = run_ba_backtest(
            ef_te, sc_te, pit_lookup, bste2, slice_panel(alpha_scores, vs, ve)
        )
        m = compute_metrics(nav_ba2_oos, hsc_te)
        all_results[f"{wn}_BA_r2_20d_alone_OOS"] = m
        print(" B2", end="")

        # ═══ BA_r2_20d_alone + RO ═══
        nav_b2ro_is = apply_regime_overlay(nav_ba2_is, rs_tr, hsc_tr)
        all_results[f"{wn}_BA_r2_20d_alone+RO_IS"] = compute_metrics(
            nav_b2ro_is, hsc_tr
        )
        nav_b2ro_oos = apply_regime_overlay(nav_ba2_oos, rs_te, hsc_te)
        m = compute_metrics(nav_b2ro_oos, hsc_te)
        all_results[f"{wn}_BA_r2_20d_alone+RO_OOS"] = m
        print(" B2R", end="")

    # ── Step 6: Aggregate ──
    print("\n\n[6/6] Aggregating results...")

    aggregate = {}
    for label in S:
        oos_sharpe_list = []
        oos_ann_list = []
        is_ann_list = []
        oos_calmar_list = []
        beats_bench = 0
        decay_list = []
        total = 0
        for win in WINDOWS:
            wn = win["name"]
            isk = f"{wn}_{label}_IS"
            oosk = f"{wn}_{label}_OOS"
            if isk in all_results and oosk in all_results:
                m_is = all_results[isk]
                m_oos = all_results[oosk]
                decay_list.append(m_oos.get("sharpe", 0) - m_is.get("sharpe", 0))
                oos_sharpe_list.append(m_oos.get("sharpe", 0))
                oos_ann_list.append(m_oos.get("ann_ret", 0))
                is_ann_list.append(m_is.get("ann_ret", 0))
                oos_calmar_list.append(m_oos.get("calmar", 0))
                if m_oos.get("ann_ret", 0) > max(m_oos.get("bench_ann", 0), 0):
                    beats_bench += 1
                total += 1
        if total > 0:
            pw = sum(1 for s in oos_sharpe_list if s > 0)
            aggregate[label] = {
                "n_windows": total,
                "avg_oos_sharpe": round(float(np.mean(oos_sharpe_list)), 4),
                "std_oos_sharpe": round(float(np.std(oos_sharpe_list)), 4),
                "avg_oos_annret": round(float(np.mean(oos_ann_list)), 4),
                "avg_oos_calmar": round(float(np.mean(oos_calmar_list)), 4),
                "avg_is_annret": round(float(np.mean(is_ann_list)), 4),
                "avg_decay": round(float(np.mean(decay_list)), 4),
                "oos_sharpe_win_rate": round(pw / total, 3),
                "beats_bench_rate": round(beats_bench / total, 3),
                "max_oos_sharpe": round(float(max(oos_sharpe_list)), 4),
                "min_oos_sharpe": round(float(min(oos_sharpe_list)), 4),
            }

    # ── Report ──
    print("\n" + "=" * 130)
    print("WALK-FORWARD v6 — REGIME OVERLAY RESULTS")
    print("=" * 130)

    print(
        f"\n{'Strategy':<28} {'AvgOOSShp':>9} {'StdShp':>7} {'AnnRet%':>8} {'Calmar':>8} {'ShpWin%':>6} {'BeatBmk':>8} {'Decay':>7} {'MinShp':>7} {'MaxShp':>7}"
    )
    print("-" * 105)
    for label in S:
        if label not in aggregate:
            continue
        a = aggregate[label]
        print(
            f"{label:<28} {a['avg_oos_sharpe']:>+7.3f}  {a['std_oos_sharpe']:>6.3f}  {a['avg_oos_annret'] * 100:>+6.1f}%  {a['avg_oos_calmar']:>7.3f}  {a['oos_sharpe_win_rate']:>5.0%}  {a['beats_bench_rate']:>6.0%}  {a['avg_decay']:>+6.3f}  {a['min_oos_sharpe']:>+6.3f}  {a['max_oos_sharpe']:>+6.3f}"
        )

    print(f"\n{'─' * 130}")
    print(f"{'Per-Window OOS Sharpe':^130}")
    print(f"{'─' * 130}")
    hdr = f"{'Strategy':<28}"
    for w in WINDOWS:
        hdr += f" {w['name']:>12}"
    print(hdr)
    print("-" * 130)
    for label in S:
        if label not in aggregate:
            continue
        row = f"{label:<28}"
        for win in WINDOWS:
            oosk = f"{win['name']}_{label}_OOS"
            shp = all_results.get(oosk, {}).get("sharpe", np.nan)
            row += f" {shp:>+11.3f}"
        print(row)

    # Regime overlay impact analysis
    print(f"\n{'=' * 90}")
    print("REGIME OVERLAY IMPACT (RO vs baseline)")
    print(f"{'=' * 90}")
    baseline_pairs = [
        ("PureAlpha", "PureAlpha+RO"),
        ("BA_risk_mom_dom", "BA_risk_mom_dom+RO"),
        ("BA_r2_20d_alone", "BA_r2_20d_alone+RO"),
    ]
    for b, r in baseline_pairs:
        if b in aggregate and r in aggregate:
            ba = aggregate[b]
            ra = aggregate[r]
            d_sharpe = ra["avg_oos_sharpe"] - ba["avg_oos_sharpe"]
            d_std = ra["std_oos_sharpe"] - ba["std_oos_sharpe"]
            d_min = ra["min_oos_sharpe"] - ba["min_oos_sharpe"]
            d_max = ra["max_oos_sharpe"] - ba["max_oos_sharpe"]
            print(f"\n  {b:24s} → {r}")
            print(
                f"    Sharpe Δ: {d_sharpe:+.3f}  (base {ba['avg_oos_sharpe']:+.3f} → RO {ra['avg_oos_sharpe']:+.3f})"
            )
            print(f"    Std Δ:    {d_std:+.3f}")
            print(f"    Min Δ:    {d_min:+.3f}  (worst window improvement)")
            print(f"    Max Δ:    {d_max:+.3f}")
            print(
                f"    Win rate: {ba['oos_sharpe_win_rate']:.0%} → {ra['oos_sharpe_win_rate']:.0%}"
            )

    # Combined analysis: which window benefits most from RO?
    print(f"\n{'=' * 90}")
    print("WINDOW-LEVEL REGIME OVERLAY BENEFIT")
    print(f"{'=' * 90}")
    for win in WINDOWS:
        wn = win["name"]
        print(f"\n  {wn}:")
        for b, r in [
            ("PureAlpha", "PureAlpha+RO"),
            ("BA_risk_mom_dom", "BA_risk_mom_dom+RO"),
            ("BA_r2_20d_alone", "BA_r2_20d_alone+RO"),
        ]:
            bk = f"{wn}_{b}_OOS"
            rk = f"{wn}_{r}_OOS"
            bs = all_results.get(bk, {}).get("sharpe", np.nan)
            rs = all_results.get(rk, {}).get("sharpe", np.nan)
            if not np.isnan(bs) and not np.isnan(rs):
                d = rs - bs
                print(f"    {b:20s}: {bs:+.3f} → {r:20s}: {rs:+.3f} (Δ={d:+.3f})")

    print(f"\n{'=' * 60}")
    print(f"Total time: {time.time() - t0:.0f}s")
    print(f"Saved: {OUT}")

    result_data = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_strategies": len(S),
            "windows": [
                {
                    "name": w["name"],
                    "train": f"{w['train'][0]}~{w['train'][1]}",
                    "test": f"{w['test'][0]}~{w['test'][1]}",
                }
                for w in WINDOWS
            ],
            "signal_weights": SP,
            "signal_windows": SW,
            "exposure": {"low": EX_LOW, "high": EX_HIGH, "min": MIN_EX},
            "regime_rebalance": {"freq_days": RO_FREQ, "emergency": EMERGENCY},
            "cost_bps": {
                "etf_round_trip": ETF_COST * 10000,
                "stock_round_trip": STOCK_COST * 10000,
                "regime_overlay": REGIME_COST * 10000,
            },
        },
        "signal_summary": {
            "high_risk_days": len(high_risk),
            "low_risk_days": len(low_risk),
            "total_days": len(regime_signals_full),
        },
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "aggregate": aggregate,
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)
    print("Done.")


if __name__ == "__main__":
    main()
