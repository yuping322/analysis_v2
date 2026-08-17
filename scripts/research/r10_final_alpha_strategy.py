#!/usr/bin/env python3
"""R10 Final Alpha Strategy — CAPSTONE: 6 variants comparison.

Variant A: Pure Beta (baseline) — 27 ETF rotation, 20d momentum*R2 score,
           top-3, monthly rebalance, 30% cash threshold
Variant B: Pure Beta + RSRS gate — A + RSRS modified z-score on HS300
Variant C: Pure Beta + north gate — A + 10d cumulative north net inflow
Variant D: Beta + Top-50 momentum overlay — 80% A + 20% top-5 large-cap momentum
Variant E: Beta + reversal overlay — 80% A + 20% reversal long-only (top-10%)
Variant F: Combined — 70% A + 10% top-50 + 10% reversal + 10% cash

Period: 2020-01-01 -> 2026-06-30
Costs: COMM=0.0005, SLIP_E=0.0003, SLIP_S=0.001, STAMP=0.0005

Output: data_cache/temp/reports/r10_final_alpha/report.md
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

START = "2020-01-01"
END = "2026-06-30"
IS_END = "2024-12-31"
COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0003
STAMP = 0.0005

BN = 3
CASH_P = 0.3
VPW = 0.3
FREQ = "ME"
CASH_C = "511880.SH"

REV_WIN = 30
REV_TOP_PCT = 0.10
REV_MIN_AMT = 20_000_000

T50_K = 5
T50_WIN = 20
T50_HOLD = 20

NORTH_GATE_WIN = 10
RSRS_N = 18
RSRS_M = 600
RSRS_THRESH = 0.7

OUT = Path("data_cache/temp/reports/r10_final_alpha")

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


# Core functions (v3_final compat)
def rm(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    ss_res = np.sum((y - p) ** 2)
    ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    r2 = 1 - ss_res / ss_tot
    return (np.exp(s * 250) - 1) * r2


def cs(close, w=20):
    m = close.rolling(w).apply(rm, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * v


def met(nav, bench=None):
    if len(nav) < 5:
        return {"ar": 0, "sp": 0, "mdd": 0, "cl": 0, "av": 0, "mw": 0, "ptime": 0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0, "sp": 0, "mdd": 0, "cl": 0, "av": 0, "mw": 0, "ptime": 0}
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(r)) - 1
    av = r.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    c = (1 + r).cumprod()
    dd = (c - c.cummax()) / c.cummax()
    mdd = dd.min()
    cl = ar / abs(mdd) if mdd < 0 else float("inf")
    mw = float(((1 + r).resample("ME").prod() - 1 > 0).mean())
    nonzero = (r.abs() > 1e-8).sum()
    ptime = nonzero / len(r) if len(r) > 0 else 0
    m = {
        "ar": round(ar, 4),
        "sp": round(sp, 4),
        "mdd": round(mdd, 4),
        "cl": round(cl, 4),
        "av": round(av, 4),
        "mw": round(mw, 4),
        "ptime": round(ptime, 4),
    }
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = r.index.intersection(br.index)
        ex = r.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(r)) - 1
        m["ir"] = round(ir, 4)
        m["ba"] = round(ba, 4)
    yret = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    m["yr"] = yret
    return m


# RSRS
def compute_rsrs(high, low):
    n = len(high)
    slopes = np.full(n, np.nan)
    r2s = np.full(n, np.nan)
    for i in range(RSRS_N - 1, n):
        y = high.iloc[i - RSRS_N + 1 : i + 1].values.astype(float)
        x = low.iloc[i - RSRS_N + 1 : i + 1].values.astype(float)
        mk = np.isfinite(x) & np.isfinite(y)
        if mk.sum() < RSRS_N // 2:
            continue
        try:
            coeffs = np.polyfit(x[mk], y[mk], 1)
            s = coeffs[0]
            yh = s * x[mk] + coeffs[1]
            ssr = np.sum((y[mk] - yh) ** 2)
            sst = np.sum((y[mk] - np.mean(y[mk])) ** 2)
            r2 = 1 - ssr / sst if sst > 0 else 0
            slopes[i] = s
            r2s[i] = r2
        except Exception:
            continue
    scores = np.full(n, np.nan)
    for i in range(RSRS_M - 1, n):
        w = slopes[i - RSRS_M + 1 : i + 1]
        v = w[np.isfinite(w)]
        if len(v) < RSRS_M // 2:
            continue
        z = (v[-1] - np.mean(v)) / max(np.std(v), 1e-10)
        scores[i] = z * r2s[i] if pd.notna(r2s[i]) else z
    return pd.Series(scores, index=high.index)


# Pure Beta backtest
def bt_pb(etf_c, es, north=None, rsrs_reg=None):
    """Pure Beta: 27 ETF rotation, top-3, monthly. Optional gates."""
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    pos = []
    regime = "BUY"
    days_in = 0
    ec = set(etf_c.columns)
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]
        if rsrs_reg is not None and y in rsrs_reg.index:
            sig = rsrs_reg.get(y)
            if pd.notna(sig):
                regime = sig
                if regime == "SELL":
                    pos = []
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in ec and t in etf_c.index and y in etf_c.index:
                    vt = etf_c.at[t, it]
                    vy = etf_c.at[y, it]
                    if pd.notna(vt) and pd.notna(vy) and vy > 0:
                        dr += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
            days_in += 1
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if t not in rd:
            continue
        if north is not None:
            go = north.get(t, True) if t in north.index else True
            if not go:
                pos = [(CASH_C, 1.0)]
                nav.iloc[i] *= 1 - (COMM * 2 + SLIP_E * 2)
                continue
        if rsrs_reg is not None and regime == "SELL":
            pos = [(CASH_C, 1.0)]
            nav.iloc[i] *= 1 - (COMM * 2 + SLIP_E * 2)
            continue
        if rsrs_reg is not None and regime == "KEEP":
            continue
        s = es.loc[y].dropna().sort_values(ascending=False)
        if len(s) == 0:
            continue
        if s.iloc[0] <= s.quantile(CASH_P):
            pos = [(CASH_C, 1.0)]
            nav.iloc[i] *= 1 - (COMM * 2 + SLIP_E * 2)
            continue
        top = s.head(BN).index.tolist()
        pos = [(e, 1.0 / len(top)) for e in top]
        nav.iloc[i] *= 1 - (COMM * 2 + SLIP_E * 2)
    ptime = days_in / (len(dates) - 1) if len(dates) > 1 else 0
    return nav, ptime


# Vectorized slope*R2 for top-50 momentum
def slope_r2_vec(sub, n):
    t = np.arange(n, dtype=float)
    tc = t - t.mean()
    tv = (tc**2).sum()
    if tv == 0:
        return np.full(sub.shape[1], np.nan)
    lp = np.log(sub)
    ym = lp.mean(0)
    s = (tc[:, None] * (lp - ym[None, :])).sum(0) / tv
    yc = lp - ym[None, :]
    sst = (yc**2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(sst > 0, s**2 * tv / sst, 0.0)
    return s * r2


# Top-50 momentum strategy (standalone NAV)
def bt_t50(close, mv, lu, ld):
    dates = close.index.tolist()
    # Top-50 mask by circulating_market_cap
    top50 = pd.DataFrame(False, index=close.index, columns=close.columns)
    cmv = mv.reindex(close.index)
    for dt in cmv.index:
        r = cmv.loc[dt].dropna()
        if len(r) >= 50:
            top50.loc[dt, r.nlargest(50).index] = True
    # Stale filter
    st = pd.DataFrame(False, index=close.index, columns=close.columns)
    sc = lu.columns.intersection(ld.columns).intersection(close.columns)
    sd = lu.index.intersection(ld.index).intersection(close.index)
    if len(sc) and len(sd):
        mid = (lu.loc[sd, sc] + ld.loc[sd, sc]) / 2
        st.loc[sd, sc] = (lu.loc[sd, sc] - ld.loc[sd, sc]) / mid.replace(
            0, np.nan
        ) < 0.10
    # IPO filter
    ipo = pd.DataFrame(False, index=close.index, columns=close.columns)
    for sym in close.columns:
        fv = close[sym].first_valid_index()
        if fv is not None:
            cut = fv + pd.Timedelta(days=60)
            ipo.loc[(ipo.index >= fv) & (ipo.index < cut), sym] = True
    # Limit-up filter
    lup = pd.DataFrame(False, index=close.index, columns=close.columns)
    cs_ = lu.columns.intersection(close.columns)
    cd_ = lu.index.intersection(close.index)
    if len(cs_) and len(cd_):
        u = lu.loc[cd_, cs_].ffill(limit=10)
        lup.loc[cd_, cs_] = close.loc[cd_, cs_] >= (u * 0.999)
    # Rebalance every T50_HOLD days
    rebals = dates[::T50_HOLD]
    raw = pd.DataFrame(0.0, index=dates, columns=close.columns)
    for rd in rebals:
        if rd not in close.index:
            continue
        ti = dates.index(rd)
        if ti < T50_WIN:
            continue
        cand = (
            top50.loc[rd]
            & ~st.loc[rd].fillna(False)
            & ~ipo.loc[rd].fillna(False)
            & ~lup.loc[rd].fillna(False)
        )
        ci = cand[cand].index
        if len(ci) < T50_K:
            continue
        sub = close.loc[dates[ti - T50_WIN + 1] : rd, ci].dropna(axis=1, how="any")
        if sub.shape[1] < T50_K:
            continue
        srv = slope_r2_vec(sub.values, T50_WIN)
        if np.isnan(srv).all():
            continue
        raw.loc[rd, sub.columns[np.argsort(-srv)[:T50_K]]] = 1.0 / T50_K
    wgt = pd.DataFrame(0.0, index=dates, columns=close.columns)
    for i, rd in enumerate(rebals):
        if rd not in raw.index:
            continue
        nxt = rebals[i + 1] if i + 1 < len(rebals) else dates[-1] + pd.Timedelta(days=1)
        mask = (close.index >= rd) & (close.index < nxt)
        wgt.loc[mask] = raw.loc[rd].values
    wgt = wgt.where(close.notna(), 0.0)
    pos_w = wgt.shift(1).fillna(0.0)
    gross = (pos_w * close.pct_change()).sum(1)
    trn = (pos_w - pos_w.shift(1)).abs().sum(1).fillna(0.0)
    net = (gross - trn * 0.00175).fillna(0.0)
    return (1 + net).cumprod()


# Reversal overlay (long-only, top-10%)
def bt_rev(close, amount):
    rev = -close.pct_change(REV_WIN)
    liq = amount.rolling(20, min_periods=10).mean() > REV_MIN_AMT
    listed = close.apply(lambda c: c.notna().cumsum() >= 60)
    dates = close.index.tolist()
    rd_set = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    nav = pd.Series(1.0, index=dates)
    pos = {}
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]
        if pos:
            dr = 0.0
            for sym, w in pos.items():
                if sym not in close.columns:
                    continue
                vt = close.at[t, sym] if t in close.index else np.nan
                vy = close.at[y, sym] if y in close.index else np.nan
                if pd.notna(vt) and pd.notna(vy) and vy > 0:
                    dr += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if t not in rd_set:
            continue
        sc = rev.loc[y]
        ok = liq.loc[y] & listed.loc[y]
        sc = sc.where(ok).dropna()
        if len(sc) < 20:
            continue
        npick = max(10, int(len(sc) * REV_TOP_PCT))
        top = sc.sort_values(ascending=False).head(npick).index.tolist()
        if len(top) == 0:
            continue
        new_p = {s: 1.0 / len(top) for s in top}
        old_set = set(pos.keys())
        new_set = set(new_p.keys())
        to = 1 - len(old_set & new_set) / max(len(old_set | new_set), 1)
        nav.iloc[i] *= max(0.95, 1 - to * (0.001 + 0.0005 + 0.0005))
        pos = new_p
    return nav


# Data loaders
def load_etf(con):
    cs_ = ", ".join(repr(c) for c in EC)
    df = con.execute(
        f"SELECT etf_code AS s, date AS d, close FROM "
        f"read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True) "
        f"WHERE etf_code IN ({cs_}) AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf = (
        df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
    )
    etf.index = pd.to_datetime(etf.index)
    return etf[[c for c in EC if c in etf.columns]]


def load_index(con, code="000300.SH"):
    df = con.execute(
        f"SELECT date d, high, low, close FROM "
        f"read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet', union_by_name=True) "
        f"WHERE index_code='{code}' AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    df = df.drop_duplicates("d").set_index("d").sort_index()
    df.index = pd.to_datetime(df.index)
    df.columns = [c.lower() for c in df.columns]
    return df


def load_north(con):
    df = con.execute(
        f"SELECT date d, north_net_inflow FROM "
        f"read_parquet('data_cache/market_data/daily/north_money/**/*.parquet', union_by_name=True) "
        f"WHERE date>='{START}' AND date<='{END}' ORDER BY date"
    ).fetchdf()
    return df.drop_duplicates("d").set_index("d")["north_net_inflow"].sort_index()


def load_stocks(con):
    print("    Loading stock_daily...")
    df = con.execute(
        f"SELECT UPPER(symbol) sym, date d, close, amount FROM "
        f"read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) "
        f"WHERE close>0 AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    df["d"] = pd.to_datetime(df["d"])
    df = df.drop_duplicates(["d", "sym"])
    close = df.pivot(index="d", columns="sym", values="close").sort_index()
    amount = df.pivot(index="d", columns="sym", values="amount").sort_index()
    print("    Loading stock_valuation...")
    mv = con.execute(
        f"SELECT UPPER(symbol) sym, date d, circulating_market_cap FROM "
        f"read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True) "
        f"WHERE circulating_market_cap>0 AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    mv["d"] = pd.to_datetime(mv["d"])
    mv = (
        mv.drop_duplicates(["d", "sym"])
        .pivot(index="d", columns="sym", values="circulating_market_cap")
        .sort_index()
    )
    print("    Loading stk_limit_price...")
    lu = con.execute(
        f"SELECT UPPER(symbol) sym, date d, limit_up_price FROM "
        f"read_parquet('data_cache/market_data/daily/stk_limit_price/**/*.parquet', union_by_name=True) "
        f"WHERE date>='{START}' AND date<='{END}'"
    ).fetchdf()
    ld = con.execute(
        f"SELECT UPPER(symbol) sym, date d, limit_down_price FROM "
        f"read_parquet('data_cache/market_data/daily/stk_limit_price/**/*.parquet', union_by_name=True) "
        f"WHERE date>='{START}' AND date<='{END}'"
    ).fetchdf()
    for x in [lu, ld]:
        x["d"] = pd.to_datetime(x["d"])
    lu = (
        lu.drop_duplicates(["d", "sym"])
        .pivot(index="d", columns="sym", values="limit_up_price")
        .sort_index()
    )
    ld = (
        ld.drop_duplicates(["d", "sym"])
        .pivot(index="d", columns="sym", values="limit_down_price")
        .sort_index()
    )
    return close, amount, mv, lu, ld


# Report helpers
def fmt_row(label, m):
    ir = f"{m.get('ir', 0):.2f}" if "ir" in m else "-"
    pt = f"{m.get('ptime', 1) * 100:.0f}%" if "ptime" in m else "-"
    return (
        "| "
        + label
        + " | "
        + f"{m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | {m['cl']:.2f} | {ir} | "
        f"{m['av']:.2%} | {m['mw']:.0%} | {pt} |"
    )


def yearly_table(rm, keys):
    yrs = sorted(set().union(*[set(rm[k]["f"]["yr"].keys()) for k in keys]))
    hdr_cols = " | ".join(f"{k:<28s}" for k in keys)
    lines = ["| Year | " + hdr_cols + " |"]
    sep = "|" + "-" * 7 + "|" + "|".join("-" * 29 for _ in keys) + "|"
    lines.append(sep)
    for y in yrs:
        cells = []
        for k in keys:
            v = rm[k]["f"]["yr"].get(y, 0)
            cells.append(
                f"{v:>+9.2%}" if isinstance(v, (int, float)) else "      -      "
            )
        lines.append(f"| {y:<6s} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    t0 = time.time()
    con = duckdb.connect()

    print("=" * 70)
    print("  R10 FINAL ALPHA — CAPSTONE 6-VARIANT COMPARISON")
    print("=" * 70)

    print("\n[1/6] Loading ETF data...")
    etf_c = load_etf(con)
    print(f"  ETF: {etf_c.shape}")

    print("\n[2/6] Loading HS300 index...")
    idx = load_index(con)
    print(f"  Index: {idx.shape}")

    print("\n[3/6] Loading north money...")
    north = load_north(con)
    north = north.reindex(etf_c.index).fillna(0)
    print(f"  North: {len(north)} days")

    print("\n[4/6] Loading all-stock panels (~5000 stocks)...")
    close_all, amount_all, mv_all, lu_all, ld_all = load_stocks(con)
    print(f"  close: {close_all.shape}, amount: {amount_all.shape}")
    con.close()

    print("\n[5/6] Computing signals...")
    es = cs(etf_c)
    print(f"  ETF scores: {es.shape}")

    rsrs = compute_rsrs(idx["high"], idx["low"])
    rsrs = rsrs.reindex(etf_c.index)
    rr = pd.Series("KEEP", index=rsrs.index, dtype=object)
    rr[rsrs < -RSRS_THRESH] = "SELL"
    rr[rsrs > RSRS_THRESH] = "BUY"
    rr[rsrs.isna()] = np.nan
    print(
        f"  RSRS: BUY={(rr == 'BUY').sum()} SELL={(rr == 'SELL').sum()} KEEP={(rr == 'KEEP').sum()}"
    )

    nc = north.rolling(NORTH_GATE_WIN, min_periods=NORTH_GATE_WIN).sum()
    ng = nc >= 0
    print(f"  North gate closed: {(~ng).mean():.1%} of days")

    bench = idx["close"].reindex(etf_c.index)
    bnav = bench / bench.iloc[0]

    print("\n[6/6] Running 6 variants...\n")

    navs = {}
    pts = {}

    # A: Pure Beta
    t_sub = time.time()
    print("  [A] Pure Beta (baseline)...", end="", flush=True)
    navs["A"], pts["A"] = bt_pb(etf_c, es)
    print(f" {time.time() - t_sub:.1f}s")

    # B: +RSRS gate
    t_sub = time.time()
    print("  [B] Pure Beta + RSRS gate...", end="", flush=True)
    navs["B"], pts["B"] = bt_pb(etf_c, es, rsrs_reg=rr)
    print(f" {time.time() - t_sub:.1f}s")

    # C: +North gate
    t_sub = time.time()
    print("  [C] Pure Beta + north gate...", end="", flush=True)
    navs["C"], pts["C"] = bt_pb(etf_c, es, north=ng)
    print(f" {time.time() - t_sub:.1f}s")

    nav_a_r1 = navs["A"] / navs["A"].iloc[0]

    # D: +Top-50 overlay
    t_sub = time.time()
    print("  [D] Beta + Top-50 momentum overlay...", end="", flush=True)
    t50_nav = bt_t50(close_all, mv_all, lu_all, ld_all)
    t50_nav = t50_nav.reindex(etf_c.index).ffill().fillna(1.0)
    t50_nav = t50_nav / t50_nav.iloc[0]
    navs["D"] = 0.8 * nav_a_r1 + 0.2 * t50_nav
    pts["D"] = pts["A"]
    print(f" {time.time() - t_sub:.1f}s")

    # E: +Reversal overlay
    t_sub = time.time()
    print("  [E] Beta + Reversal overlay...", end="", flush=True)
    rnav = bt_rev(close_all, amount_all)
    rnav = rnav.reindex(etf_c.index).ffill().fillna(1.0)
    rnav = rnav / rnav.iloc[0]
    navs["E"] = 0.8 * nav_a_r1 + 0.2 * rnav
    pts["E"] = pts["A"]
    print(f" {time.time() - t_sub:.1f}s")

    # F: Combined
    t_sub = time.time()
    print("  [F] Combined (70/10/10/10)...", end="", flush=True)
    navs["F"] = 0.7 * nav_a_r1 + 0.1 * t50_nav + 0.1 * rnav + 0.1
    pts["F"] = pts["A"]
    print(f" {time.time() - t_sub:.1f}s")

    # Metrics
    variants = [
        ("A", "A: Pure Beta (baseline)"),
        ("B", "B: Pure Beta + RSRS gate"),
        ("C", "C: Pure Beta + north gate"),
        ("D", "D: Beta + Top-50 mom overlay (80/20)"),
        ("E", "E: Beta + Reversal overlay (80/20)"),
        ("F", "F: Combined (70/10/10/10)"),
    ]
    results = {}
    for k, lbl in variants:
        mf = met(navs[k], bnav)
        mf["ptime"] = pts[k]
        im = navs[k].index <= pd.Timestamp(IS_END)
        om = ~im
        mi = met(navs[k][im], bnav[im] if bnav[im].sum() > 0 else None)
        mo = met(navs[k][om], bnav[om] if bnav[om].sum() > 0 else None)
        results[k] = {"label": lbl, "f": mf, "is": mi, "oos": mo, "nav": navs[k]}
        print(
            f"    {lbl:<36s}  AR={mf['ar']:.2%}  SP={mf['sp']:.2f}  MDD={mf['mdd']:.2%}  IR={mf.get('ir', 0):.2f}"
        )

    bmm = met(bnav, bnav)
    print(
        f"    {'HS300 (benchmark)':<36s}  AR={bmm['ar']:.2%}  SP={bmm['sp']:.2f}  MDD={bmm['mdd']:.2%}"
    )

    keys = ["A", "B", "C", "D", "E", "F"]

    # Write report
    OUT.mkdir(parents=True, exist_ok=True)
    hdr = "| Variant | Ann. Return | Sharpe | Max DD | Calmar | IR | Vol | MWin | %InMkt |"
    sep = "|---------|------------:|-------:|-------:|-------:|---:|----:|-----:|-------:|"

    L = []
    L.append("# R10 Final Alpha Strategy — CAPSTONE (6 Variants)")
    L.append("")
    L.append(
        f"**Period**: {START} -> {END}  |  **IS**: 2020-2024  |  **OOS**: 2025-2026"
    )
    L.append(f"**Generated**: {pd.Timestamp.now():%Y-%m-%d %H:%M}")
    L.append("")
    L.append("## Background")
    L.append("")
    L.append("| # | Finding | Source | Effect |")
    L.append("|---|---------|--------|--------|")
    L.append(
        "| 1 | ETF momentum works (IC=+0.04, Sharpe 0.67 on rotation) | R2 | Core baseline |"
    )
    L.append(
        "| 2 | A-GU 25d momentum = reversal (IC=-0.05) | R2 | Avoid stock momentum |"
    )
    L.append(
        "| 3 | Top-50 large-cap positive momentum IC (+0.0187) | R5 | Top-50 only |"
    )
    L.append(
        "| 4 | Reversal `-close.pct_change(30)` IC=+0.080 (fwd=30) | R1 | Stock reversal |"
    )
    L.append("| 5 | North gate may help | R3 | Top-level filter |")
    L.append(
        "| 6 | RSRS gate helps DD on ETF rotation | rsrs_top_gate | DD insurance |"
    )
    L.append("| 7 | V3_final Pure Beta = 19.36%/0.67 | R10_v4 | Baseline to beat |")
    L.append("")
    L.append("## Methodology")
    L.append("")
    L.append("- **ETF pool (all)**: 27 ETFs (broad+mkt+sector+overseas+bonds)")
    L.append("- **Scoring**: 20d log-slope*R2 (momentum) + 30% vol rank composite")
    L.append("- **Top-3 monthly rebalance**, cash if momentum < 30th pct")
    L.append(
        f"- **RSRS gate (B)**: HS300 18d slope*R2 / 600d z-score, thr={RSRS_THRESH}"
    )
    L.append(f"- **North gate (C)**: {NORTH_GATE_WIN}d cumulative inflow < 0 -> cash")
    L.append("- **Top-50 (D)**: Top-5 by mcap, 20d slope*R2, 20d hold, 20% weight")
    L.append(
        f"- **Reversal (E)**: long top-{int(REV_TOP_PCT * 100)}% by -close.pct_change({REV_WIN}), liq>20M/d, 20%"
    )
    L.append("- **Combined (F)**: 70% A + 10% top50 + 10% reversal + 10% cash")
    L.append(
        f"- **Costs**: COMM={COMM:.2%}, SLIP_E={SLIP_E:.2%}, SLIP_S={SLIP_S:.2%}, STAMP={STAMP:.2%} (stocks)"
    )
    L.append("")

    L.append("## Full Period (2020-01 ~ 2026-06)")
    L.append("")
    L.append(hdr)
    L.append(sep)
    for k in keys:
        L.append(fmt_row(results[k]["label"], results[k]["f"]))
    L.append("")

    L.append("## In-Sample (2020-2024)")
    L.append("")
    L.append(hdr)
    L.append(sep)
    for k in keys:
        L.append(fmt_row(results[k]["label"], results[k]["is"]))
    L.append("")

    L.append("## Out-of-Sample (2025-2026)")
    L.append("")
    L.append(hdr)
    L.append(sep)
    for k in keys:
        L.append(fmt_row(results[k]["label"], results[k]["oos"]))
    L.append("")

    L.append("## HS300 Benchmark")
    L.append("")
    L.append(
        f"- AR: {bmm['ar']:.2%} | Sharpe: {bmm['sp']:.2f} | MDD: {bmm['mdd']:.2%} | Vol: {bmm['av']:.2%}"
    )
    L.append("")

    L.append("## Year-by-Year Returns")
    L.append("")
    L.append(yearly_table(results, keys))
    L.append("")

    # Delta vs baseline
    L.append("## Head-to-Head vs Baseline (A)")
    L.append("")
    ca = results["A"]
    dhdr = "| Variant | Delta AR | Delta Sharpe | Delta MDD | OOS Delta AR | OOS Delta Sharpe |"
    dsep = "|---------|---------:|-------------:|----------:|-------------:|-----------------:|"
    L.append(dhdr)
    L.append(dsep)
    for k in keys:
        if k == "A":
            continue
        v = results[k]
        dar = v["f"]["ar"] - ca["f"]["ar"]
        dsp = v["f"]["sp"] - ca["f"]["sp"]
        dmdd = v["f"]["mdd"] - ca["f"]["mdd"]
        doar = v["oos"]["ar"] - ca["oos"]["ar"]
        dosp = v["oos"]["sp"] - ca["oos"]["sp"]
        L.append(
            "| " + v["label"] + " | "
            f"{dar:+.2%} | {dsp:+.2f} | {dmdd:+.2%} | {doar:+.2%} | {dosp:+.2f} |"
        )
    L.append("")

    # Winner analysis
    L.append("## Winner Analysis")
    L.append("")
    cs_sc = {k: results[k]["is"]["sp"] + 0.5 * results[k]["oos"]["sp"] for k in keys}
    rnk = sorted(keys, key=lambda k: cs_sc[k], reverse=True)
    rnk_ar = sorted(keys, key=lambda k: results[k]["f"]["ar"], reverse=True)
    rnk_sp = sorted(keys, key=lambda k: results[k]["f"]["sp"], reverse=True)

    L.append(
        f"- **Best AR**: {results[rnk_ar[0]]['label']} ({results[rnk_ar[0]]['f']['ar']:.2%})"
    )
    L.append(
        f"- **Best Sharpe**: {results[rnk_sp[0]]['label']} ({results[rnk_sp[0]]['f']['sp']:.2f})"
    )
    L.append("")
    csl = " > ".join(k + "(" + f"{cs_sc[k]:.3f}" + ")" for k in rnk)
    L.append(f"- **Combined (IS+0.5*OOS)**: {csl}")
    L.append("")

    # Significance test
    L.append("## Significance vs Baseline")
    L.append("")
    L.append("| Variant | Combined Score | Delta vs A | +10% Sharpe? |")
    L.append("|---------|---------------:|-----------:|:------------:|")
    base_sp = ca["f"]["sp"]
    for k in keys:
        dc = cs_sc[k] - cs_sc["A"]
        spi = (results[k]["f"]["sp"] / base_sp - 1) if base_sp > 0 else 0
        if spi > 0.10:
            sig = "YES"
        elif spi > 0:
            sig = "MARGINAL"
        else:
            sig = "NO"
        L.append(f"| {results[k]['label']} | {cs_sc[k]:.3f} | {dc:+.3f} | {sig} |")
    L.append("")

    # Gate effects
    L.append("## Gate Effect Analysis")
    L.append("")
    for gn, ga, gb in [
        ("RSRS Gate (B vs A)", "A", "B"),
        ("North Gate (C vs A)", "A", "C"),
    ]:
        a = results[ga]["f"]
        b = results[gb]["f"]
        L.append(f"### {gn}")
        L.append(
            f"- AR: {b['ar'] - a['ar']:+.2%} | Sharpe: {b['sp'] - a['sp']:+.2f} | MDD: {b['mdd'] - a['mdd']:+.2%}"
        )
        L.append(
            f"- %InMkt: {b.get('ptime', 1) * 100:.0f}% vs {a.get('ptime', 1) * 100:.0f}%"
        )
        L.append("")

    # Overlay standalone
    L.append("## Overlay Standalone Performance")
    L.append("")
    t50m = met(t50_nav, bnav)
    rvm = met(rnav, bnav)
    L.append(
        f"- **Top-50 standalone**: AR={t50m['ar']:.2%}  SP={t50m['sp']:.2f}  MDD={t50m['mdd']:.2%}  IR={t50m.get('ir', 0):.2f}"
    )
    L.append(
        f"- **Reversal standalone**: AR={rvm['ar']:.2%}  SP={rvm['sp']:.2f}  MDD={rvm['mdd']:.2%}  IR={rvm.get('ir', 0):.2f}"
    )
    L.append("")

    # Recommendation
    wnk = rnk[0]
    L.append("## Recommendation & Conclusion")
    L.append("")
    if wnk == "A":
        L.append("### The baseline Pure Beta (A) remains the best strategy.")
        L.append(
            "- No add-on improves on the pure 27-ETF rotation in combined IS+OOS score."
        )
        L.append(
            "- ETF rotation captures the momentum premium cleanly with low turnover."
        )
        L.append(
            "- Alpha overlays dilute the strong ETF signal; gates cut returns by going to cash at wrong times."
        )
    else:
        wl = results[wnk]["label"]
        L.append(f"### {wl} adds value over Pure Beta baseline.")
        if wnk in ("B", "C"):
            L.append(
                f"- MDD: {results[wnk]['f']['mdd']:.2%} vs {results['A']['f']['mdd']:.2%} (gate variant)"
            )
            L.append(
                "- Use when risk tolerance is constrained; otherwise Pure Beta captures more return."
            )
        elif wnk in ("D", "E"):
            L.append(
                f"- Adds diversifying alpha sources. AR: {results[wnk]['f']['ar']:.2%} vs {results['A']['f']['ar']:.2%}."
            )
        else:
            L.append("- Balanced allocation suitable as single-vehicle strategy.")
    L.append("")

    # Appendix
    L.append("## Appendix")
    L.append("")
    L.append("### RSRS Score Statistics")
    L.append("")
    L.append("| Stat | Value |")
    L.append("|------|-------|")
    L.append(f"| Mean | {rsrs.mean():.4f} |")
    L.append(f"| Std | {rsrs.std():.4f} |")
    L.append(f"| Min | {rsrs.min():.4f} |")
    L.append(f"| Max | {rsrs.max():.4f} |")
    L.append(f"| NaN | {rsrs.isna().sum()} |")
    L.append(
        f"| BUY (>+{RSRS_THRESH})  | {(rsrs > RSRS_THRESH).sum()} ({(rsrs > RSRS_THRESH).mean():.1%}) |"
    )
    L.append(
        f"| SELL (<-{RSRS_THRESH}) | {(rsrs < -RSRS_THRESH).sum()} ({(rsrs < -RSRS_THRESH).mean():.1%}) |"
    )
    L.append("")
    L.append("### North Money Gate")
    L.append("")
    L.append("| Stat | Value |")
    L.append("|------|-------|")
    L.append(f"| Window | {NORTH_GATE_WIN}d cumulative |")
    L.append(f"| Days closed | {(~ng).sum()} ({(~ng).mean():.1%}) |")
    for y in range(2020, 2027):
        yg = ng[ng.index.year == y]
        if len(yg):
            L.append(f"| {y} closed | {(~yg).sum()} ({(~yg).mean():.1%}) |")
    L.append("")

    L.append("### Per-Variant Detail")
    L.append("")
    for k in keys:
        r = results[k]
        L.append(f"#### {r['label']}")
        L.append("")
        L.append("| Metric | Full | IS (2020-2024) | OOS (2025-2026) |")
        L.append("|--------|-----:|---------------:|----------------:|")
        for metric, lbl, fs in [
            ("ar", "Ann. Return", "{:.2%}"),
            ("sp", "Sharpe", "{:.2f}"),
            ("mdd", "Max DD", "{:.2%}"),
            ("cl", "Calmar", "{:.2f}"),
            ("av", "Volatility", "{:.2%}"),
            ("mw", "Monthly Win Rate", "{:.0%}"),
            ("ptime", "% In Market", "{:.0%}"),
        ]:
            vf = fs.format(r["f"].get(metric, 0))
            vi = fs.format(r["is"].get(metric, 0))
            vo = fs.format(r["oos"].get(metric, 0))
            L.append(f"| {lbl} | {vf} | {vi} | {vo} |")
        if "ir" in r["f"]:
            L.append(
                f"| IR vs HS300 | {r['f']['ir']:.2f} | {r['is'].get('ir', 0):.2f} | {r['oos'].get('ir', 0):.2f} |"
            )
            L.append(
                f"| HS300 AR | {r['f'].get('ba', 0):.2%} | "
                f"{r['is'].get('ba', 0):.2%} | "
                f"{r['oos'].get('ba', 0):.2%} |"
            )
        L.append("")

    L.append("---")
    L.append(
        f"*Generated by `scripts/research/r10_final_alpha_strategy.py` in "
        f"{time.time() - t0:.0f}s*"
    )

    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")

    # Save JSON
    jr = {}
    for k in keys:
        jr[k] = {
            "label": results[k]["label"],
            "full": {kk: vv for kk, vv in results[k]["f"].items() if kk != "yr"},
            "insample": {kk: vv for kk, vv in results[k]["is"].items() if kk != "yr"},
            "oosample": {kk: vv for kk, vv in results[k]["oos"].items() if kk != "yr"},
            "yearly": results[k]["f"]["yr"],
            "combined_score": cs_sc[k],
        }
    (OUT / "results.json").write_text(
        json.dumps(jr, indent=2, default=str, ensure_ascii=False)
    )

    # Save NAVs
    ndf = pd.DataFrame({k: results[k]["nav"] for k in keys})
    ndf["HS300"] = bnav
    ndf.to_parquet(OUT / "navs.parquet")

    # Plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        ax = axes[0]
        for i, k in enumerate(keys):
            ax.plot(
                results[k]["nav"].index,
                results[k]["nav"].values,
                label=results[k]["label"],
                lw=1.5,
                color=colors[i],
            )
        ax.plot(bnav.index, bnav.values, "k--", alpha=0.6, label="HS300")
        ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls=":", alpha=0.5)
        ax.set_title("R10 Final Alpha — NAV (6 Variants)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        ax = axes[1]
        for i, k in enumerate(keys):
            dd = results[k]["nav"] / results[k]["nav"].cummax() - 1
            ax.fill_between(
                dd.index,
                dd.values,
                0,
                alpha=0.3,
                color=colors[i],
                label=results[k]["label"],
            )
        ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls=":", alpha=0.5)
        ax.set_title("Drawdown")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "navs.png", dpi=150)
        plt.close()
        print(f"\n  Chart: {OUT / 'navs.png'}")
    except Exception as e:
        print(f"\n  Chart skip: {e}")

    print(f"\n{'=' * 70}")
    print("  DONE")
    print(f"{'=' * 70}")
    print(f"  Time: {time.time() - t0:.0f}s")
    for k in keys:
        r = results[k]
        print(
            f"  {r['label']:<36s}  AR={r['f']['ar']:.2%}  SP={r['f']['sp']:.2f}  "
            f"MDD={r['f']['mdd']:.2%}  IR={r['f'].get('ir', 0):.2f}"
        )
    print(f"  Report: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
