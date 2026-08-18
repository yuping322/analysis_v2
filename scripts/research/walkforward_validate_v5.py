#!/usr/bin/env python3
"""
Walk-Forward Validation v5 — Multi-Beta Factor + Alpha Layer.

Building on v4 + factor_search_beta findings.

Key question from factor search:
  risk_mom_dom (risk_mom20 0.5 + rel_strength 0.25 + r2_20d 0.25)
  → Avg OOS Sharpe +0.564 vs v3_simple +0.150

Now tests:
  1. Which Beta config is most robust across regimes?
  2. Does layering Alpha on top of improved Beta now work better than either alone?

Strategies:
  Beta-only:    v3_simple (baseline), risk_mom_dom (best), trend_boosted (2nd best)
  Alpha-only:   PureAlpha (same as v4, HS300 stock selection)
  Beta+Alpha:   Each Beta + Alpha layer → 3 combined strategies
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

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/walkforward_v5_{TS}")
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

# ═══════════════════════════════════════════════════════════════════════════════
# Beta Factor Configs (from factor_search_beta results)
# ═══════════════════════════════════════════════════════════════════════════════

BETA_CONFIGS: OrderedDict[str, OrderedDict] = OrderedDict(
    [
        ("v3_simple", OrderedDict([("risk_mom20", 1.0)])),
        (
            "risk_mom_dom",
            OrderedDict(
                [("risk_mom20", 0.50), ("rel_strength", 0.25), ("r2_20d", 0.25)]
            ),
        ),
        (
            "trend_boosted",
            OrderedDict(
                [
                    ("mom20", 0.35),
                    ("rel_strength", 0.20),
                    ("r2_20d", 0.25),
                    ("lowvol_20d", 0.20),
                ]
            ),
        ),
        ("r2_20d_alone", OrderedDict([("r2_20d", 1.0)])),
    ]
)

# ═══════════════════════════════════════════════════════════════════════════════
# Factor Computation
# ═══════════════════════════════════════════════════════════════════════════════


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
    except np.linalg.LinAlgError:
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


def compute_beta_scores(close, volume, config, hs300_close=None):
    """Compute beta factor composite score. Returns composite_score_df."""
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
    """Compute alpha factor composite. Returns composite_score_df."""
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


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════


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


# ═══════════════════════════════════════════════════════════════════════════════
# PIT Helpers
# ═══════════════════════════════════════════════════════════════════════════════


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


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Engines
# ═══════════════════════════════════════════════════════════════════════════════


def run_beta_backtest(etf_close, beta_scores):
    """Pure Beta backtest (monthly ETF rotation, top 3 by score)."""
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


def run_alpha_backtest(stock_close, pit_lookup, alpha_scores, top_n=20):
    """Pure Alpha (HS300 stock selection, monthly rebalance)."""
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
                    try:
                        pr = (
                            stock_close.loc[today, item] / stock_close.loc[yd, item] - 1
                        )
                        dr += w * pr if np.isfinite(pr) else 0
                    except:
                        pass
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


def run_ba_backtest(etf_close, stock_close, pit_lookup, beta_scores, alpha_scores):
    """Beta+Alpha layer: Beta chooses 3 ETFs → Alpha picks stocks in sector."""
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
                    try:
                        pr = (
                            stock_close.loc[today, item] / stock_close.loc[yd, item] - 1
                        )
                        dr += w * pr if np.isfinite(pr) else 0
                    except:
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
            is_stock = False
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
                            is_stock = True
                        else:
                            new_pos.append((e, ew))
                    else:
                        new_pos.append((e, ew))
            if new_pos:
                cost = STOCK_COST if is_stock else ETF_COST
                if pos:
                    nav.iloc[i] *= 1 - cost
                pos = new_pos
    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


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


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    print("=" * 70)
    print("WALK-FORWARD VALIDATION v5 — Multi-Beta + Alpha Layer")
    print("=" * 70)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    print(f"  Beta configs: {list(BETA_CONFIGS.keys())}")
    print("  Strategies: Beta-only (4) + PureAlpha (1) + Beta+Alpha (4) = 9")
    print()

    # ── Step 1: Load Data ──
    print("[1/5] Loading data...")
    etf_close_full, etf_volume_full = load_etf_data(DATA_START, DATA_END)
    pit_lookup, hs300_syms = load_pit_and_industry()
    hs300_close_full = etf_close_full.get("510300.SH")
    stock_close_full, stock_val_full = load_stock_data(hs300_syms, DATA_START, DATA_END)
    print(f"  Total dates: {len(etf_close_full)}")

    # ── Step 2: Pre-compute Beta scores ──
    print("\n[2/5] Computing Beta factor scores for all configs...")
    beta_scores_all = {}
    for bname, bconfig in BETA_CONFIGS.items():
        score = compute_beta_scores(
            etf_close_full, etf_volume_full, bconfig, hs300_close_full
        )
        beta_scores_all[bname] = score
        print(f"  Beta {bname:16s}: {score.shape}")

    # ── Step 3: Pre-compute Alpha scores ──
    print("\n[3/5] Computing Alpha factor scores...")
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

    # ── Step 4: Run walk-forward windows ──
    print("\n[4/5] Running walk-forward windows...")
    S = (
        [f"B_{k}" for k in BETA_CONFIGS]
        + ["PureAlpha"]
        + [f"BA_{k}" for k in BETA_CONFIGS]
    )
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
        hsc_tr = (
            slice_panel(hs300_close_full, ts, te)
            if hs300_close_full is not None
            else None
        )
        hsc_te = (
            slice_panel(hs300_close_full, vs, ve)
            if hs300_close_full is not None
            else None
        )

        # Beta-only
        for bname in BETA_CONFIGS:
            bstr = slice_panel(beta_scores_all[bname], ts, te)
            nav = run_beta_backtest(ef_tr, bstr)
            all_results[f"{wn}_B_{bname}_IS"] = compute_metrics(nav, hsc_tr)
            bste = slice_panel(beta_scores_all[bname], vs, ve)
            nav = run_beta_backtest(ef_te, bste)
            m = compute_metrics(nav, hsc_te)
            all_results[f"{wn}_B_{bname}_OOS"] = m
            print(" .", end="", flush=True)

        # PureAlpha
        nav = run_alpha_backtest(
            sc_tr, pit_lookup, slice_panel(alpha_scores, ts, te), BROAD_TOP_N
        )
        all_results[f"{wn}_PureAlpha_IS"] = compute_metrics(nav, hsc_tr)
        nav = run_alpha_backtest(
            sc_te, pit_lookup, slice_panel(alpha_scores, vs, ve), BROAD_TOP_N
        )
        m = compute_metrics(nav, hsc_te)
        all_results[f"{wn}_PureAlpha_OOS"] = m
        print(" .", end="", flush=True)

        # Beta+Alpha combo
        for bname in BETA_CONFIGS:
            bstr = slice_panel(beta_scores_all[bname], ts, te)
            nav = run_ba_backtest(
                ef_tr, sc_tr, pit_lookup, bstr, slice_panel(alpha_scores, ts, te)
            )
            all_results[f"{wn}_BA_{bname}_IS"] = compute_metrics(nav, hsc_tr)
            bste = slice_panel(beta_scores_all[bname], vs, ve)
            nav = run_ba_backtest(
                ef_te, sc_te, pit_lookup, bste, slice_panel(alpha_scores, vs, ve)
            )
            m = compute_metrics(nav, hsc_te)
            all_results[f"{wn}_BA_{bname}_OOS"] = m
            print(" .", end="", flush=True)

    # ── Step 5: Aggregate ──
    print("\n\n[5/5] Aggregating results...")

    strat_keys = []
    for bname in BETA_CONFIGS:
        strat_keys.append((f"B_{bname}", f"{wn}_B_{bname}_IS", f"{wn}_B_{bname}_OOS"))
    strat_keys.append(("PureAlpha", f"{wn}_PureAlpha_IS", f"{wn}_PureAlpha_OOS"))
    for bname in BETA_CONFIGS:
        strat_keys.append(
            (f"BA_{bname}", f"{wn}_BA_{bname}_IS", f"{wn}_BA_{bname}_OOS")
        )

    # Rebuild with proper key pattern
    strat_keys = []
    for bname in BETA_CONFIGS:
        strat_keys.append((f"B_{bname}", "B_" + bname, "_B_" + bname))
    strat_keys.append(("PureAlpha", "PureAlpha", "_PureAlpha"))
    for bname in BETA_CONFIGS:
        strat_keys.append((f"BA_{bname}", "BA_" + bname, "_BA_" + bname))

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
    print("WALK-FORWARD v5 — RESULTS")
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

    # Key takeaways
    print("\n" + "=" * 130)
    print("KEY TAKEAWAYS")
    print("=" * 130)

    # Best Beta
    beta_labels = [f"B_{k}" for k in BETA_CONFIGS]
    if beta_labels:
        best = max(
            beta_labels, key=lambda x: aggregate.get(x, {}).get("avg_oos_sharpe", -999)
        )
        if best in aggregate:
            a = aggregate[best]
            print(
                f"\n  Best Beta: {best} (OOS Sharpe μ={a['avg_oos_sharpe']:+.3f}, σ={a['std_oos_sharpe']:.3f})"
            )
            print(
                f"    Win rate: {a['oos_sharpe_win_rate']:.0%}, Beat benchmark: {a['beats_bench_rate']:.0%}"
            )

    # Best BA
    ba_labels = [f"BA_{k}" for k in BETA_CONFIGS]
    if ba_labels:
        best_ba = max(
            ba_labels, key=lambda x: aggregate.get(x, {}).get("avg_oos_sharpe", -999)
        )
        if best_ba in aggregate:
            a = aggregate[best_ba]
            print(
                f"\n  Best Beta+Alpha: {best_ba} (OOS Sharpe μ={a['avg_oos_sharpe']:+.3f}, σ={a['std_oos_sharpe']:.3f})"
            )
            print(
                f"    Win rate: {a['oos_sharpe_win_rate']:.0%}, Beat benchmark: {a['beats_bench_rate']:.0%}"
            )

    # Compare BA vs Beta-only vs PureAlpha
    if "PureAlpha" in aggregate:
        pa = aggregate["PureAlpha"]
        print(
            f"\n  PureAlpha: OOS Sharpe μ={pa['avg_oos_sharpe']:+.3f}, σ={pa['std_oos_sharpe']:.3f}"
        )

    print("\n  [BA vs Beta comparison]")
    for label in ba_labels:
        if label not in aggregate:
            continue
        ba = aggregate[label]
        beta_name = label[3:]  # BA_xxx → xxx
        bkey = f"B_{beta_name}"
        if bkey in aggregate:
            bet = aggregate[bkey]
            delta = ba["avg_oos_sharpe"] - bet["avg_oos_sharpe"]
            label2 = f"  {label}"
            info = f"BA Shp={ba['avg_oos_sharpe']:+.3f} vs B Shp={bet['avg_oos_sharpe']:+.3f}, Δ={delta:+.3f}"
            if delta > 0.1:
                info += " ✅ Alpha adds value on top of Beta"
            elif delta > 0:
                info += " ⚠️ Marginal Alpha improvement"
            else:
                info += " ❌ Alpha destroys Beta returns"
            print(f"{label2:<30} {info}")

    # Regime analysis
    print("\n  [Regime Dependence]")
    for label in S:
        if label not in aggregate:
            continue
        a = aggregate[label]
        avg = a["avg_oos_sharpe"]
        std = a["std_oos_sharpe"]
        if abs(avg) > 0:
            ratio = std / abs(avg)
            label2 = f"  {label}:"
            if ratio > 1.5:
                print(f"{label2:<30} HIGH regime dependence (σ/μ={ratio:.1f}x)")
            elif ratio > 0.8:
                print(f"{label2:<30} MODERATE regime dependence (σ/μ={ratio:.1f}x)")
            else:
                print(f"{label2:<30} LOW regime dependence (σ/μ={ratio:.1f}x)")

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
            "cost_bps": {
                "etf_round_trip": ETF_COST * 10000,
                "stock_round_trip": STOCK_COST * 10000,
            },
        },
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "aggregate": aggregate,
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)
    print("Done.")


if __name__ == "__main__":
    main()
