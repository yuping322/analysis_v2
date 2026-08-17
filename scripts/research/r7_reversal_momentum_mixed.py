#!/usr/bin/env python3
"""R7: Reversal + Momentum MIXED stock-picking factor.

Tests whether combining 20d reversal and 20d momentum in a single z-scored
stock-selection score beats either alone. ETF layer is pure momentum (top-2),
stocks within chosen industries are picked by mixed score.

Variants:
    A: w=1.00  Pure reversal stock picking
    B: w=0.75  Reversal-heavy
    C: w=0.50  Equal mix
    D: w=0.25  Momentum-heavy
    E: w=0.00  Pure momentum stock picking
    F: --      Pure ETF (no stock picking)

Score = w * z(reversal_20d) + (1-w) * z(momentum_20d)
  reversal_20d  = -close.pct_change(20)            (buy recent losers)
  momentum_20d  = close.pct_change(20)             (buy recent winners)
  z             = cross-sectional rank-percent (0..1)

Period: 2020-01-01 -> 2026-06-30      Rebalance: monthly
Costs: COMM=0.0005, SLIP_S=0.001 (stocks), SLIP_E=0.0003 (ETF), STAMP=0.0005
Infrastructure: v3_final EM mapping + HS300 PIT proxy (BN=2, AN=5, BRD=20).

Output: data_cache/temp/reports/r7_mixed_factor/{report.md, result.json}
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------- Config ---------------------------------------
START, END = "2020-01-01", "2026-06-30"
IS_END = "2024-12-31"
COMM, SLIP_S, SLIP_E, STAMP = 0.0005, 0.001, 0.0003, 0.0005
BN, AN, BRD = 2, 5, 20  # BN=top ETF, AN=stocks per industry, BRD=broad basket
CASH_P = 0.3  # 30% cash-gate threshold
VPW = 0.3  # vol-penalty weight (kept from v3_final for ETF score)
MIN_I = 3  # min stocks to pick from an industry
FREQ = "ME"
CASH_C = "511880.SH"
W_LIST = [1.00, 0.75, 0.50, 0.25, 0.00]
OUT = Path("data_cache/temp/reports/r7_mixed_factor")

# 27 ETF pool (v3_final)
EC = {
    "510300.SH": "HS300",
    "510050.SH": "SZ50",
    "510500.SH": "ZZ500",
    "512100.SH": "ZZ1000",
    "159915.SZ": "CYB",
    "588000.SH": "KC50",
    "512880.SH": "ZQ",
    "512800.SH": "YH",
    "512200.SH": "FDC",
    "512690.SH": "J",
    "159928.SZ": "XF",
    "512010.SH": "YY",
    "512170.SH": "YL",
    "512760.SH": "XP",
    "512480.SH": "BDT",
    "515700.SH": "XNYC",
    "515030.SH": "XNYC2",
    "515050.SH": "TX",
    "159980.SZ": "YS",
    "518880.SH": "HJ",
    "513100.SH": "NZ",
    "513500.SH": "BP500",
    "513050.SH": "ZGHLW",
    "513180.SH": "HSKJ",
    "511010.SH": "GZ",
    "511220.SH": "CTZ",
    "511880.SH": "HB",
}

# EM mapping: ETF -> industry (or sentinel for broad/external/cash)
EM = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "515700.SH": "汽车",
    "515030.SZ": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "510300.SH": "__b__",
    "510050.SH": "__b__",
    "510500.SH": "__b__",
    "512100.SH": "__b__",
    "159915.SZ": "__b__",
    "588000.SH": "__b__",
    "513100.SH": "__e__",
    "513500.SH": "__e__",
    "513050.SH": "__e__",
    "513180.SH": "__e__",
    "518880.SH": "__e__",
    "511010.SH": "__c__",
    "511220.SH": "__c__",
    "511880.SH": "__c__",
}


# ---------------------------- Scoring helpers ------------------------------
def momentum_slope(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / max(ss_tot, 1e-10)
    return (np.exp(s * 250) - 1) * r2


def etf_composite_score(close, w=20):
    """20d slope*R2 momentum rank + 20d vol rank (VPW=0.3) — pure-momentum ETF layer."""
    m = close.rolling(w).apply(momentum_slope, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * v


def stock_z_panel(close, w=20):
    """Cross-sectional rank-percent of 20d return, in [-0.5, 0.5]."""
    ret = close.pct_change(w)
    return ret.rank(axis=1, pct=True) - 0.5


def stock_vol_z_panel(close, w=20):
    """Cross-sectional rank-percent of 20d volatility (lower vol = higher z)."""
    vol = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    return (1.0 - vol.rank(axis=1, pct=True)) - 0.5  # invert: low vol ranks high


def stock_mixed_score(close, w_mix: float, w=20):
    """Score = w_mix * z(reversal_20d) + (1-w_mix) * z(momentum_20d) + VPW * (1-vol).

    reversal_20d  = -close.pct_change(20)            -> high rank for losers
    momentum_20d  =  close.pct_change(20)            -> high rank for winners
    Both are z-scored cross-sectionally (rank-percent - 0.5).
    Vol penalty preserved from v3_final (lower vol = higher score).
    """
    ret = close.pct_change(w)
    z_mom = ret.rank(axis=1, pct=True) - 0.5
    z_rev = (1.0 - ret.rank(axis=1, pct=True)) - 0.5  # mirror about 0
    mixed = w_mix * z_rev + (1.0 - w_mix) * z_mom
    vol = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v_z = (1.0 - vol.rank(axis=1, pct=True)) - 0.5
    return (1 - VPW) * mixed + VPW * v_z


def stock_momentum_score(close, w=20):
    """v3_final momentum stock score (kept for variant E / F fallback logic)."""
    m = close.rolling(w).apply(momentum_slope, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * (1 - v)


# ---------------------------- Metrics --------------------------------------
def metrics(nav, bench=None):
    nav = nav.dropna()
    if len(nav) < 5:
        return {"ar": 0.0, "sp": 0.0, "mdd": 0.0, "cl": 0.0, "av": 0.0, "mw": 0.0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0.0, "sp": 0.0, "mdd": 0.0, "cl": 0.0, "av": 0.0, "mw": 0.0}
    ar = float((nav.iloc[-1] / nav.iloc[0]) ** (250 / len(r)) - 1)
    av = float(r.std() * np.sqrt(250))
    sp = float(ar / av) if av > 0 else 0.0
    c = (1 + r).cumprod()
    dd = (c - c.cummax()) / c.cummax()
    mdd = float(dd.min())
    cl = float(ar / abs(mdd)) if mdd < 0 else float("inf")
    ym = (1 + r).resample("ME").prod() - 1
    mw = float((ym > 0).mean()) if len(ym) > 0 else 0.0
    out = {
        "ar": round(ar, 4),
        "sp": round(sp, 4),
        "mdd": round(mdd, 4),
        "cl": round(cl, 4),
        "av": round(av, 4),
        "mw": round(mw, 4),
    }
    if bench is not None:
        bench = bench.dropna()
        bi = r.index.intersection(bench.index)
        if len(bi) > 5:
            ex = r.loc[bi] - bench.pct_change().dropna().loc[bi]
            ir = (
                float(ex.mean() * 250 / (ex.std() * np.sqrt(250)))
                if ex.std() > 0
                else 0.0
            )
            ba = float((bench.iloc[-1] / bench.iloc[0]) ** (250 / len(r)) - 1)
            out["ir"] = round(ir, 4)
            out["ba"] = round(ba, 4)
    yret, yr_win = {}, {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    for y in sorted(ym.index.year.unique()):
        ym_y = ym[ym.index.year == y]
        if len(ym_y):
            yr_win[str(y)] = round(float((ym_y > 0).mean()), 4)
    out["yr"] = yret
    out["yr_win"] = yr_win
    return out


# ---------------------------- HS300 proxy ----------------------------------
def build_hs300(con):
    periods = [
        ("2020-06-01", "2020-05-29"),
        ("2020-12-01", "2020-11-30"),
        ("2021-06-01", "2021-05-31"),
        ("2021-12-01", "2021-11-30"),
        ("2022-06-01", "2022-05-31"),
        ("2022-12-01", "2022-11-30"),
        ("2023-06-01", "2023-05-31"),
        ("2023-12-01", "2023-11-30"),
        ("2024-06-01", "2024-05-31"),
        ("2024-12-01", "2024-11-29"),
        ("2025-06-01", "2025-05-30"),
        ("2025-12-01", "2025-11-28"),
        ("2026-06-01", "2026-05-29"),
    ]
    proxy = {}
    for eff, val in periods:
        df = None
        for off in [0, -1, 1, -2, 2]:
            d = pd.Timestamp(val) + pd.Timedelta(days=off)
            try:
                df = con.execute(
                    f"SELECT symbol, circulating_market_cap FROM read_parquet("
                    f"'data_cache/market_data/daily/stock_valuation/date={d:%Y-%m-%d}/*.parquet', "
                    f"union_by_name=True) WHERE circulating_market_cap>0 "
                    f"ORDER BY circulating_market_cap DESC LIMIT 300"
                ).fetchdf()
                if len(df) >= 300:
                    break
            except Exception:
                pass
        if df is None or len(df) < 300:
            print(f"  WARN: no HS300 data for {eff}")
            continue
        syms = sorted(
            f"{s.split('.')[0]}.SH"
            if s.split(".")[0].startswith("6")
            else f"{s.split('.')[0]}.SZ"
            for s in df["symbol"]
        )
        proxy[eff] = syms
        print(f"  HS300@{eff}: {len(syms)} stocks")
    return proxy


def h300(proxy, date):
    for eff in sorted(proxy.keys(), reverse=True):
        if date >= pd.Timestamp(eff):
            return proxy[eff]
    return list(proxy.values())[0] if proxy else []


# ---------------------------- Backtest -------------------------------------
def backtest(etf_c, st_c, i2s, hs_p, name, stock_scorer, use_stocks=True):
    t0 = time.time()
    print(f"\n  [{name}] use_stocks={use_stocks} ...")

    etf_scores = etf_composite_score(etf_c)

    stock_scores = None
    if use_stocks and st_c is not None and st_c.shape[1] > 0:
        stock_scores = stock_scorer(st_c)
        hist_active = st_c.notna().cumsum() >= 250
        active_aligned = hist_active.reindex(etf_c.index, method="ffill").fillna(False)

    bench = etf_c["510300.SH"] / etf_c["510300.SH"].iloc[0]
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    positions = []
    ec = set(etf_c.columns)
    sc = set(st_c.columns) if use_stocks and st_c is not None else set()

    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        if positions:
            dr = 0.0
            for item, w in positions:
                if item in ec:
                    if t in etf_c.index and y in etf_c.index:
                        vt, vy = etf_c.loc[t, item], etf_c.loc[y, item]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
                elif item in sc:
                    if t in st_c.index and y in st_c.index:
                        vt, vy = st_c.loc[t, item], st_c.loc[y, item]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rd:
            continue

        cur = h300(hs_p, t)
        hs = set(cur)
        st = etf_scores.loc[y]
        ss_ = st.dropna().sort_values(ascending=False)
        if len(ss_) == 0:
            continue
        if ss_.iloc[0] <= ss_.quantile(CASH_P):
            positions = [(CASH_C, 1.0)]
            nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
            continue

        top = ss_.head(BN).index.tolist()
        ew = 1.0 / len(top)
        np_ = []
        for e in top:
            mapping = EM.get(e, "__e__")
            if isinstance(mapping, list):
                for ind in mapping:
                    candidates = [
                        s
                        for s in i2s.get(ind, [])
                        if s in hs
                        and s in sc
                        and (
                            not use_stocks
                            or (
                                s in active_aligned.columns and active_aligned.loc[y, s]
                            )
                        )
                    ]
                    if len(candidates) < MIN_I:
                        continue
                    if not use_stocks:
                        np_.append((e, ew / len(mapping)))
                        break
                    scores = (
                        stock_scores.loc[y, candidates]
                        .dropna()
                        .sort_values(ascending=False)
                    )
                    if len(scores) == 0:
                        continue
                    iw = ew / len(mapping)
                    sw = iw / min(AN, len(scores))
                    for s in scores.head(AN).index:
                        np_.append((s, sw))
            elif mapping == "__b__":
                candidates = [
                    s
                    for s in cur
                    if s in sc
                    and (
                        not use_stocks
                        or (s in active_aligned.columns and active_aligned.loc[y, s])
                    )
                ]
                if not candidates or not use_stocks:
                    np_.append((e, ew))
                    continue
                scores = (
                    stock_scores.loc[y, candidates]
                    .dropna()
                    .sort_values(ascending=False)
                )
                if len(scores) == 0:
                    np_.append((e, ew))
                    continue
                sw = ew / min(BRD, len(scores))
                for s in scores.head(BRD).index:
                    np_.append((s, sw))
            elif mapping in ("__e__", "__c__"):
                np_.append((e, ew))
            else:
                candidates = [
                    s
                    for s in i2s.get(mapping, [])
                    if s in hs
                    and s in sc
                    and (
                        not use_stocks
                        or (s in active_aligned.columns and active_aligned.loc[y, s])
                    )
                ]
                if len(candidates) < MIN_I or not use_stocks:
                    np_.append((e, ew))
                    continue
                scores = (
                    stock_scores.loc[y, candidates]
                    .dropna()
                    .sort_values(ascending=False)
                )
                if len(scores) == 0:
                    np_.append((e, ew))
                    continue
                sw = ew / min(AN, len(scores))
                for s in scores.head(AN).index:
                    np_.append((s, sw))

        if not np_:
            np_ = [(e, 1.0 / len(top)) for e in top] if top else [(CASH_C, 1.0)]
        has_ss = any(item in sc for item, _ in np_)
        slip = SLIP_S if (use_stocks and has_ss) else SLIP_E
        cost = COMM * 2 + slip * 2 + (STAMP if has_ss else 0)
        nav.iloc[i] *= max(0.80, 1 - cost)
        positions = np_
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")

    print(f"    Done [{time.time() - t0:.1f}s]")
    full = metrics(nav, bench)
    in_ = nav.index <= pd.Timestamp(IS_END)
    out_ = ~in_
    is_nav = nav[in_]
    oos_nav = nav[out_]
    is_bench = bench[in_] if len(bench[in_]) > 0 else None
    oos_bench = bench[out_] if len(bench[out_]) > 0 else None
    return {
        "full": full,
        "is": metrics(is_nav, is_bench),
        "oos": metrics(oos_nav, oos_bench),
        "nav": nav,
        "bench": bench,
    }


# ---------------------------- Reporting ------------------------------------
def fmt_row(label, m):
    ir_str = f"{m['ir']:.2f}" if "ir" in m else "-"
    return (
        f"| {label:30s} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | "
        f"{m['cl']:.2f} | {m['mw']:.0%} | {ir_str} |"
    )


def to_serializable(d):
    if isinstance(d, dict):
        return {k: to_serializable(v) for k, v in d.items()}
    if isinstance(d, (np.floating, np.integer)):
        return float(d)
    if isinstance(d, pd.Series):
        return {str(k): float(v) for k, v in d.items()}
    return d


def run():
    t0 = time.time()
    con = duckdb.connect()

    print("Loading ETF data...")
    codes = ", ".join(repr(c) for c in EC)
    df = con.execute(
        f"SELECT etf_code AS symbol, date, close FROM "
        f"read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', "
        f"union_by_name=True) WHERE etf_code IN ({codes}) "
        f"AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf_c = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  ETF: {etf_c.shape} [{time.time() - t0:.0f}s]")

    print("Building HS300 proxy...")
    hs_p = build_hs300(con)

    print("Loading industry map...")
    indf = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
    col = "industry_l1" if "industry_l1" in indf.columns else "industry"
    im_ = {k: v for k, v in zip(indf["symbol"], indf[col], strict=False) if pd.notna(v)}
    i2s = {}
    for s, i in im_.items():
        i2s.setdefault(i, []).append(s)
    print(f"  {len(im_)} stocks -> {len(i2s)} industries")

    all_ = ", ".join(repr(s.upper()) for s in sorted(im_))
    print(f"  Loading stock data for ~{len(im_)} industry-mapped stocks...")
    sdf = con.execute(
        f"SELECT UPPER(symbol) AS symbol, date, close FROM "
        f"read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', "
        f"union_by_name=True) WHERE UPPER(symbol) IN ({all_}) "
        f"AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    all_hs = set()
    for v in hs_p.values():
        all_hs.update(v)
    extra = all_hs - set(im_.keys())
    if extra:
        xtra = ", ".join(repr(s.upper()) for s in sorted(extra))
        df2 = con.execute(
            f"SELECT UPPER(symbol) AS symbol, date, close FROM "
            f"read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', "
            f"union_by_name=True) WHERE UPPER(symbol) IN ({xtra}) "
            f"AND date>='{START}' AND date<='{END}'"
        ).fetchdf()
        sdf = pd.concat([sdf, df2], ignore_index=True)
    st_c = (
        sdf.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  Stock: {st_c.shape} [{time.time() - t0:.1f}s]")
    con.close()

    st_ind = st_c[list(im_.keys())]

    # Build variants A-E (mixed factor scan) + F (pure ETF)
    variant_specs = [
        (
            "A w=1.00 (pure reversal)",
            lambda c, w=W_LIST[0]: stock_mixed_score(c, w),
            True,
        ),
        ("B w=0.75 (rev-heavy)", lambda c, w=W_LIST[1]: stock_mixed_score(c, w), True),
        ("C w=0.50 (equal mix)", lambda c, w=W_LIST[2]: stock_mixed_score(c, w), True),
        ("D w=0.25 (mom-heavy)", lambda c, w=W_LIST[3]: stock_mixed_score(c, w), True),
        (
            "E w=0.00 (pure momentum)",
            lambda c, w=W_LIST[4]: stock_mixed_score(c, w),
            True,
        ),
        ("F Pure ETF (no stock)", lambda c: stock_momentum_score(c), False),
    ]

    results = {}
    for name, scorer, use_st in variant_specs:
        r = backtest(etf_c, st_ind, i2s, hs_p, name, scorer, use_stocks=use_st)
        results[name] = r
        print(f"\n{'=' * 70}\n  {name}\n{'=' * 70}")
        for p, l in [
            ("full", "Full"),
            ("is", "IS 2020-2024"),
            ("oos", "OOS 2025-2026"),
        ]:
            m = r[p]
            ir_str = f" IR={m['ir']:.2f}" if "ir" in m else ""
            print(
                f"  [{l}] AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} "
                f"Cal={m['cl']:.2f} MW={m['mw']:.0%}{ir_str}"
            )

    total_time = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------------- Markdown report --------------------------------
    lines = []
    lines.append("# R7: Reversal + Momentum MIXED Factor — Stock-Picking Scan\n")
    lines.append(
        f"**Period**: {START} ~ {END}  |  **Rebalance**: Monthly  |  "
        f"**Run**: {time.strftime('%Y-%m-%d %H:%M:%S')}  |  **Elapsed**: {total_time:.0f}s\n"
    )
    lines.append("## Background\n")
    lines.append(
        "Previous research found A-share individual stocks favor **reversal** "
        "(IC ≈ +0.05) over **momentum** (IC ≈ -0.05), yet in **Top-50 large caps** "
        "momentum turns slightly positive (IC ≈ +0.02), and **industry-level ETF** "
        "rotation momentum is clearly positive (IC ≈ +0.04).\n"
    )
    lines.append(
        "This suggests a 2-layer design: pure-momentum ETF up top, "
        "and a **reversal+momentum mix** for stock selection within industries. "
        "This script scans the mixing weight **w** on the stock score:\n"
    )
    lines.append(
        "> **Score = w · z(reversal_20d) + (1-w) · z(momentum_20d) + VPW · (1-vol_z)**\n"
    )
    lines.append(
        "> where reversal_20d = -close.pct_change(20), momentum_20d = +close.pct_change(20), "
        "z = cross-sectional rank-percent minus 0.5, VPW = 0.30.\n"
    )
    lines.append("## Setup\n")
    lines.append("| Component | Detail |")
    lines.append("|-----------|--------|")
    lines.append(
        f"| **ETF universe** | {len(EC)} ETFs (broad, industry, intl, fixed-income) |"
    )
    lines.append(
        "| **ETF scoring** | 20d slope×R² momentum rank + 20d vol rank (VPW=0.30) |"
    )
    lines.append(f"| **ETF selection** | Top-{BN} by composite score |")
    lines.append(
        "| **Stock universe** | HS300 PIT proxy (~300 stocks), filtered by ETF industry mapping |"
    )
    lines.append(
        "| **Stock score** | Mixed factor (see above); fallback to v3_final momentum for ETF-only variant |"
    )
    lines.append(
        f"| **Stock selection** | Top-{AN} per industry; top-{BRD} for broad ETFs |"
    )
    lines.append("| **Cash gate** | Top ETF composite ≤ 30th percentile → 100% cash |")
    lines.append(f"| **Rebalance** | Monthly ({FREQ}) |")
    lines.append("| **Weighting** | Equal weight across all positions |")
    lines.append("")
    lines.append("## Variants\n")
    lines.append("| Variant | w | Description |")
    lines.append("|---------|---|-------------|")
    lines.append("| **A** | 1.00 | Pure reversal stock picking |")
    lines.append("| **B** | 0.75 | Reversal-heavy mix |")
    lines.append("| **C** | 0.50 | Equal mix |")
    lines.append("| **D** | 0.25 | Momentum-heavy mix |")
    lines.append("| **E** | 0.00 | Pure momentum stock picking |")
    lines.append("| **F** | —   | Pure ETF (no stock) |")
    lines.append("")
    lines.append("## Cost Model\n")
    lines.append("| Component | Stocks | ETF |")
    lines.append("|-----------|--------|-----|")
    lines.append(f"| Commission | {COMM:.2%} | {COMM:.2%} |")
    lines.append(f"| Slippage  | {SLIP_S:.2%} | {SLIP_E:.2%} |")
    lines.append(f"| Stamp duty | {STAMP:.2%} | 0 |")
    lines.append("")
    lines.append("## Full Period Results (2020-01 ~ 2026-06)\n")
    lines.append(
        "| Variant | Ann. Return | Sharpe | Max DD | Calmar | Win Rate | Info Ratio |"
    )
    lines.append(
        "|---------|:----------:|:------:|:------:|:------:|:--------:|:----------:|"
    )
    for name, r in results.items():
        lines.append(fmt_row(name, r["full"]))
    lines.append("")
    lines.append("## IS (2020-2024) vs OOS (2025-2026)\n")
    lines.append(
        "| Variant | Period | Ann. Return | Sharpe | MDD | Calmar | Win Rate | IR |"
    )
    lines.append(
        "|---------|--------|:----------:|:-----:|:---:|:------:|:--------:|:--:|"
    )
    for name, r in results.items():
        lines.append(fmt_row(f"{name} (IS)", r["is"]))
        lines.append(fmt_row(f"{name} (OOS)", r["oos"]))
    lines.append("")
    lines.append("## Year-by-Year Returns\n")
    all_years = sorted(set().union(*(r["full"]["yr"].keys() for r in results.values())))
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name, r in results.items():
        yr_vals = [f"{r['full']['yr'].get(y, 0):.2%}" for y in all_years]
        lines.append(f"| {name:30s} | {' | '.join(yr_vals)} |")
    lines.append("")
    lines.append("## Monthly Win Rate by Year\n")
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name, r in results.items():
        yr_vals = [f"{r['full']['yr_win'].get(y, 0):.0%}" for y in all_years]
        lines.append(f"| {name:30s} | {' | '.join(yr_vals)} |")
    lines.append("")

    # ---------------------- Summary -----------------------------------------
    names = list(results.keys())
    by_ar = sorted(names, key=lambda n: results[n]["full"]["ar"], reverse=True)
    by_sp = sorted(names, key=lambda n: results[n]["full"]["sp"], reverse=True)
    by_oos = sorted(names, key=lambda n: results[n]["oos"]["ar"], reverse=True)
    best_w = None
    for n in names:
        if n.startswith("A "):
            continue
        if n.startswith("F "):
            continue
        if n == by_sp[0]:
            best_w = n
            break
    if best_w is None:
        best_w = by_ar[0]
    # extract best w value
    w_value = None
    if "w=" in best_w:
        try:
            w_value = float(best_w.split("w=")[1].split(" ")[0])
        except Exception:
            w_value = None

    ar_rank = " > ".join(f"{n}({results[n]['full']['ar']:.2%})" for n in by_ar)
    sp_rank = " > ".join(f"{n}({results[n]['full']['sp']:.2f})" for n in by_sp)
    oos_rank = " > ".join(f"{n}({results[n]['oos']['ar']:.2%})" for n in by_oos)
    lines.append("## Summary\n")
    lines.append(f"- **AR ranking**: {ar_rank}")
    lines.append(f"- **Sharpe ranking**: {sp_rank}")
    lines.append(f"- **OOS AR ranking**: {oos_rank}")
    lines.append(f"- **Best AR**: {by_ar[0]} ({results[by_ar[0]]['full']['ar']:.2%})")
    lines.append(
        f"- **Best Sharpe**: {by_sp[0]} ({results[by_sp[0]]['full']['sp']:.2f})"
    )
    lines.append(
        f"- **Best OOS AR**: {by_oos[0]} ({results[by_oos[0]]['oos']['ar']:.2%})"
    )
    lines.append("")

    # Identify best w (excluding F ETF baseline)
    stock_names = [n for n in names if not n.startswith("F ")]
    best_stock = max(stock_names, key=lambda n: results[n]["full"]["sp"])
    lines.append(f"- **Best stock-picking variant by Sharpe**: {best_stock}")
    if w_value is not None:
        lines.append(f"- **Best w (Sharpe)**: {w_value}")
    lines.append("")

    # Compare pure reversal (A) vs pure momentum (E) vs best mix
    a = results["A w=1.00 (pure reversal)"]
    e = results["E w=0.00 (pure momentum)"]
    f = results["F Pure ETF (no stock)"]
    best_mix = results[best_stock]
    lines.append("### Key Findings\n")
    lines.append(
        f"- Pure reversal (A) AR={a['full']['ar']:.2%}, Sharpe={a['full']['sp']:.2f}, MDD={a['full']['mdd']:.2%}"
    )
    lines.append(
        f"- Pure momentum (E) AR={e['full']['ar']:.2%}, Sharpe={e['full']['sp']:.2f}, MDD={e['full']['mdd']:.2%}"
    )
    lines.append(
        f"- Mix best ({best_stock}) AR={best_mix['full']['ar']:.2%}, Sharpe={best_mix['full']['sp']:.2f}, MDD={best_mix['full']['mdd']:.2%}"
    )
    lines.append(
        f"- Pure ETF baseline (F) AR={f['full']['ar']:.2%}, Sharpe={f['full']['sp']:.2f}, MDD={f['full']['mdd']:.2%}"
    )
    if best_mix["full"]["sp"] > max(a["full"]["sp"], e["full"]["sp"]):
        lines.append(
            f"- ✅ **Mixed factor ({best_stock}) beats both pure-reversal (A) and pure-momentum (E) by Sharpe**"
        )
    else:
        lines.append(
            f"- ❌ Mixed factor ({best_stock}) does not beat both pure ends — see table for which dominates."
        )
    if best_mix["full"]["sp"] > f["full"]["sp"]:
        lines.append(
            f"- ✅ **Stock layer ({best_stock}) beats pure-ETF (F) by Sharpe**"
        )
    else:
        lines.append(
            "- ⚠ **Pure ETF (F) Sharpe ≥ mixed stock strategy** — stock pick layer not adding alpha."
        )
    lines.append("")

    # OOS verdict
    best_oos = results[by_oos[0]]
    lines.append("### OOS (2025-2026) Verdict\n")
    lines.append(
        f"- Top OOS AR: **{by_oos[0]}** at {best_oos['oos']['ar']:.2%} (Sharpe={best_oos['oos']['sp']:.2f})"
    )
    if w_value is not None:
        lines.append(f"- **Best w**: **{w_value}**")
    lines.append("")

    lines.append("### Conclusion\n")
    lines.append(
        f"**Best variant**: {best_stock} — "
        f"AR={best_mix['full']['ar']:.2%}, Sharpe={best_mix['full']['sp']:.2f}, "
        f"MDD={best_mix['full']['mdd']:.2%}.  "
        f"Stock layer adds alpha over pure ETF if Sharpe(mixed) > Sharpe(F)."
    )
    if w_value is not None:
        lines.append(f"\n**Best w value**: **{w_value}**")
    lines.append(f"\n*Generated in {total_time:.0f}s*")

    report = "\n".join(lines)
    rp = OUT / "report.md"
    rp.write_text(report, encoding="utf-8")
    print(f"\nReport saved: {rp}")

    # ---------------------- JSON result ------------------------------------
    # Save NAV series (as date->value) for reproducibility
    summary = {
        "config": {
            "start": START,
            "end": END,
            "is_end": IS_END,
            "bn": BN,
            "an": AN,
            "brd": BRD,
            "cash_p": CASH_P,
            "vpw": VPW,
            "min_i": MIN_I,
            "freq": FREQ,
            "cash_code": CASH_C,
            "cost": {"comm": COMM, "slip_s": SLIP_S, "slip_e": SLIP_E, "stamp": STAMP},
            "w_list": W_LIST,
        },
        "variants": {
            name: {"full": r["full"], "is": r["is"], "oos": r["oos"]}
            for name, r in results.items()
        },
        "rankings": {
            "by_ar": by_ar,
            "by_sharpe": by_sp,
            "by_oos_ar": by_oos,
            "best_stock_variant": best_stock,
            "best_w_sharpe": w_value,
        },
    }
    (OUT / "result.json").write_text(
        json.dumps(to_serializable(summary), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Result saved: {OUT / 'result.json'}")
    print(report)


if __name__ == "__main__":
    run()
