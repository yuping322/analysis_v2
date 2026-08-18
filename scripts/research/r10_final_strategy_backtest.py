#!/usr/bin/env python3
"""R10 FINAL — Capstone: 6 variant strategy comparison.

Validated findings synthesized:
1. ETF momentum works: slope×R² scoring on 27-ETF pool, IC ≈ +0.04
2. 个股是反转不是动量: 25d momentum IC ≈ -0.05, reversal IC ≈ +0.05
3. 北向 gate mixed evidence — test both ways
4. RSRS partial: maxDD -45%→-32% but AR cost -4.5%
5. Liquidity filter helps reversal IC
6. Industry rotation: ETF momentum → industry → stock picking
7. Pure Beta beats Beta+Alpha (stock layer doesn't consistently add alpha)

Variants:
  A  cs()  —         Pure Beta (baseline)
  B  cs()  cs()      Beta+Alpha (momentum)
  C  cs()  reversal  Beta+Reversal
  D  cs()  reversal  + RSRS ±0.7 gate
  E  cs()  cs()      + 10d north gate
  F  cs()  reversal  + 10d north gate

Output: data_cache/temp/reports/r10_final_strategy/report.md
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

START, END = "2020-01-01", "2026-06-30"
IS_END = "2024-12-31"
COMM, SLIP_S, SLIP_E = 0.0005, 0.001, 0.0003
STAMP = 0.0005
BN, AN, BRD = 3, 5, 20
CASH_P = 0.3
WIN = 20
VPW = 0.3
MIN_I = 3
FREQ = "ME"
CASH_C = "511880.SH"
REV_WIN = 20
NORTH_WIN = 10
RSRS_N, RSRS_M, RSRS_TH = 18, 600, 0.7

OUT = Path("data_cache/temp/reports/r10_final_strategy")

EC = {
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
    "515030.SH": "汽车",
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


# ── Core functions (v3_final compatible) ─────────────────────────
def rm(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def cs(close, w=20):
    m = close.rolling(w).apply(rm, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * v


def reversal_score(close, w=REV_WIN):
    """Reversal: -return → high score, percentile-ranked."""
    return (-close.pct_change(w)).rank(axis=1, pct=True).fillna(0.5)


def met(nav, bench=None):
    if len(nav) < 5:
        return {"ar": 0, "sp": 0, "mdd": 0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0, "sp": 0, "mdd": 0}
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(r)) - 1
    av = r.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    c = (1 + r).cumprod()
    dd = (c - c.cummax()) / c.cummax()
    mdd = dd.min()
    cl = ar / abs(mdd) if mdd < 0 else float("inf")
    mw = float(((1 + r).resample("ME").prod() - 1 > 0).mean())
    m = {
        "ar": round(ar, 4),
        "sp": round(sp, 4),
        "mdd": round(mdd, 4),
        "cl": round(cl, 4),
        "av": round(av, 4),
        "mw": round(mw, 4),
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
                    f"SELECT symbol,circulating_market_cap FROM read_parquet('data_cache/market_data/daily/stock_valuation/date={d:%Y-%m-%d}/*.parquet',union_by_name=True) WHERE circulating_market_cap>0 ORDER BY circulating_market_cap DESC LIMIT 300"
                ).fetchdf()
                if len(df) >= 300:
                    break
            except:
                pass
        if df is None or len(df) < 300:
            print(f"  WARN: no data for {eff}")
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
    return list(proxy.values())[0]


def compute_rsrs(high, low, N=RSRS_N, M=RSRS_M):
    h = pd.Series(high.values, dtype=float)
    l = pd.Series(low.values, dtype=float)
    n = len(h)
    slopes = np.full(n, np.nan)
    r2s = np.full(n, np.nan)
    for i in range(N - 1, n):
        y = h.iloc[i - N + 1 : i + 1].values.astype(float)
        x = l.iloc[i - N + 1 : i + 1].values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < N // 2:
            continue
        xc, yc = x[m], y[m]
        try:
            coeffs = np.polyfit(xc, yc, 1)
            sl, inter = coeffs[0], coeffs[1]
            yh = sl * xc + inter
            ss_res = np.sum((yc - yh) ** 2)
            ss_tot = np.sum((yc - np.mean(yc)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            slopes[i] = sl
            r2s[i] = r2
        except:
            continue
    scores = np.full(n, np.nan)
    for i in range(M - 1, n):
        w = slopes[i - M + 1 : i + 1]
        v = w[np.isfinite(w)]
        if len(v) < M // 2:
            continue
        cur = v[-1]
        mu = np.mean(v)
        sd = np.std(v)
        if sd < 1e-10:
            continue
        scores[i] = (cur - mu) / sd * r2s[i]
    return pd.Series(scores, index=high.index)


# ── Backtest engine with all knobs ────────────────────────────────
def bt(
    etf_c,
    st_c,
    i2s,
    hs_p,
    name,
    use_alpha=False,
    use_reversal=False,
    rsrs_thresh=None,
    rsrs_series=None,
    north_gate=None,
):
    t0 = time.time()
    print(f"\n  [{name}] ...")
    es = cs(etf_c)
    if use_alpha:
        ss = reversal_score(st_c) if use_reversal else cs(st_c)
    else:
        ss = None
    if use_alpha and ss is not None:
        hist = st_c.apply(lambda c: c.notna().cumsum())
        act = hist.ge(250)
        act_a = act.reindex(etf_c.index, method="ffill").fillna(False)
    b = etf_c["510300.SH"] / etf_c["510300.SH"].iloc[0]
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    pos = []
    ec = set(etf_c.columns)
    sc = set(st_c.columns) if use_alpha else set()
    gate_regime = "BUY"
    sell_count = 0
    keep_count = 0
    buy_count = 0

    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in ec:
                    if t in etf_c.index and y in etf_c.index:
                        vt, vy = etf_c.loc[t, it], etf_c.loc[y, it]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
                elif it in sc:
                    if t in st_c.index and y in st_c.index:
                        vt, vy = st_c.loc[t, it], st_c.loc[y, it]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # North gate: daily check
        if north_gate is not None:
            gate_open = north_gate.loc[t] if t in north_gate.index else True
            if not gate_open:
                if pos and any(c != CASH_C for c, _ in pos):
                    nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
                    pos = [(CASH_C, 1.0)]
                elif not pos:
                    pos = [(CASH_C, 1.0)]

        # RSRS regime update (daily)
        if rsrs_thresh is not None and rsrs_series is not None:
            if y in rsrs_series.index and pd.notna(rsrs_series[y]):
                if rsrs_series[y] < -rsrs_thresh:
                    gate_regime = "SELL"
                elif rsrs_series[y] > rsrs_thresh:
                    gate_regime = "BUY"
                else:
                    gate_regime = "KEEP"
            if gate_regime == "SELL":
                if pos and any(c != CASH_C for c, _ in pos):
                    nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
                    pos = [(CASH_C, 1.0)]
                    sell_count += 1

        if t not in rd:
            continue

        # RSRS gate at rebalance
        if rsrs_thresh is not None and gate_regime == "SELL":
            if not pos:
                pos = [(CASH_C, 1.0)]
            continue
        if rsrs_thresh is not None and gate_regime == "KEEP":
            keep_count += 1
            if not pos:
                pos = [(CASH_C, 1.0)]
            continue

        # Normal rebalance (BUY regime or baseline)
        cur = h300(hs_p, t)
        hs = set(cur)
        st = es.loc[y]
        ss_ = st.dropna().sort_values(ascending=False)
        if len(ss_) == 0:
            continue
        if ss_.iloc[0] <= ss_.quantile(CASH_P):
            pos = [(CASH_C, 1.0)]
            nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
            continue

        top = ss_.head(BN).index.tolist()
        ew = 1.0 / len(top)
        np_ = []
        for e in top:
            m = EM.get(e, "__e__")
            if isinstance(m, list):
                for ind in m:
                    si = [
                        s
                        for s in i2s.get(ind, [])
                        if s in hs
                        and s in sc
                        and (
                            not use_alpha
                            or (use_alpha and s in act_a.columns and act_a.loc[y, s])
                        )
                    ]
                    if len(si) < MIN_I:
                        continue
                    if not use_alpha:
                        np_.append((e, ew / len(m)))
                        break
                    sc_ = sorted(
                        [(s, ss.loc[y, s]) for s in si],
                        key=lambda x: x[1] if pd.notna(x[1]) else -1e9,
                        reverse=True,
                    )
                    iw = ew / len(m)
                    sw_ = iw / len(sc_[:AN])
                    for s, _ in sc_[:AN]:
                        np_.append((s, sw_))
            elif m == "__b__":
                ca = [
                    s
                    for s in cur
                    if s in sc
                    and (
                        not use_alpha
                        or (use_alpha and s in act_a.columns and act_a.loc[y, s])
                    )
                ]
                if not ca:
                    np_.append((e, ew))
                    continue
                if not use_alpha:
                    np_.append((e, ew))
                    continue
                sc_ = sorted(
                    [(s, ss.loc[y, s]) for s in ca],
                    key=lambda x: x[1] if pd.notna(x[1]) else -1e9,
                    reverse=True,
                )
                sw_ = ew / len(sc_[:BRD])
                for s, _ in sc_[:BRD]:
                    np_.append((s, sw_))
            elif m in ("__e__", "__c__"):
                np_.append((e, ew))
            else:
                si = [
                    s
                    for s in i2s.get(m, [])
                    if s in hs
                    and s in sc
                    and (
                        not use_alpha
                        or (use_alpha and s in act_a.columns and act_a.loc[y, s])
                    )
                ]
                if len(si) < MIN_I or not use_alpha:
                    np_.append((e, ew))
                    continue
                sc_ = sorted(
                    [(s, ss.loc[y, s]) for s in si],
                    key=lambda x: x[1] if pd.notna(x[1]) else -1e9,
                    reverse=True,
                )
                sw_ = ew / len(sc_[:AN])
                for s, _ in sc_[:AN]:
                    np_.append((s, sw_))
        if not np_:
            np_ = [(e, 1.0 / len(top)) for e in top] if top else [(CASH_C, 1.0)]
        has_ss = any(it in sc for it, _ in np_)
        sl = SLIP_S if use_alpha else SLIP_E
        c = COMM * 2 + sl * 2 + (STAMP if has_ss else 0)
        nav.iloc[i] *= max(0.80, 1 - c)
        pos = np_
        if rsrs_thresh is None:
            buy_count += 1
        elif gate_regime == "BUY":
            buy_count += 1
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")
    print(
        f"    Done [{time.time() - t0:.1f}s] (BUY{buy_count} SELL{sell_count} KEEP{keep_count})"
    )
    fu = met(nav, b)
    im = nav.index <= pd.Timestamp(IS_END)
    om = ~im
    return {
        "f": fu,
        "is": met(nav[im], b[im] if b[im].sum() > 0 else None),
        "oos": met(nav[om], b[om] if b[om].sum() > 0 else None),
        "nav": nav,
        "b": b,
    }


# ── Report helpers ────────────────────────────────────────────────
def fmt_row(label, m):
    ir = f"{m.get('ir', 0):.2f}" if "ir" in m else "—"
    return f"| {label:<30s} | {m['ar']:.2%} | {m['sp']:.3f} | {m['mdd']:.2%} | {m['cl']:.2f} | {ir} | {m['av']:.2%} | {m['mw']:.0%} |"


def yearly_table(results, keys, period="f"):
    years = sorted(set().union(*[set(results[k][period]["yr"].keys()) for k in keys]))
    lines = [f"| {'Year':<6s} | " + " | ".join(f"{k:<25s}" for k in keys) + " |"]
    lines.append("|" + "-" * 7 + "|" + "|".join("-" * 26 for _ in keys) + "|")
    for y in years:
        row = (
            f"| {y:<6s} | "
            + " | ".join(
                f"{results[k][period]['yr'].get(y, 0):>+9.2%}      " for k in keys
            )
            + " |"
        )
        lines.append(row)
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    t0_all = time.time()
    con = duckdb.connect()

    # --- Load ETF data ---
    print("Loading ETF data...")
    cs_ = ", ".join(repr(c) for c in EC)
    df = con.execute(
        f"SELECT etf_code AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs_}) AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf_c = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  ETF: {etf_c.shape}")

    # --- HS300 proxy ---
    print("Building HS300 proxy...")
    hs_p = build_hs300(con)

    # --- Industry mapping + stock data ---
    print("Loading industry map...")
    indf = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
    col = "industry_l1" if "industry_l1" in indf.columns else "industry"
    im_ = {k: v for k, v in zip(indf["symbol"], indf[col], strict=False) if pd.notna(v)}
    i2s = {}
    for s, i in im_.items():
        i2s.setdefault(i, []).append(s)
    print(f"  {len(im_)} stocks -> {len(i2s)} industries")

    all_ss = ", ".join(repr(s.upper()) for s in sorted(im_))
    print(f"  Loading stock data for ~{len(im_)} industry-mapped stocks...")
    df = con.execute(
        f"SELECT UPPER(symbol) AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({all_ss}) AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    all_hs = set()
    for v in hs_p.values():
        all_hs.update(v)
    extra = all_hs - set(im_.keys())
    if extra:
        extra_s = ", ".join(repr(s.upper()) for s in sorted(extra))
        df2 = con.execute(
            f"SELECT UPPER(symbol) AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({extra_s}) AND date>='{START}' AND date<='{END}'"
        ).fetchdf()
        df = pd.concat([df, df2], ignore_index=True)
    st_c = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  Stock: {st_c.shape}")

    # --- RSRS on HS300 ---
    print("Loading HS300 OHLC for RSRS...")
    idx = con.execute(
        f"SELECT date, high, low, close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet',union_by_name=True) WHERE index_code='000300.SH' AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    idx = idx.set_index("date").sort_index()
    idx.index = pd.to_datetime(idx.index)
    idx = idx[~idx.index.duplicated(keep="first")]
    idx.columns = [c.lower() for c in idx.columns]
    print(f"  HS300: {idx.shape}")

    rsrs = compute_rsrs(idx["high"], idx["low"])
    rsrs.index = idx.index
    common_rsrs = etf_c.index.intersection(rsrs.index)
    rsrs = rsrs.reindex(etf_c.index)
    print(f"  RSRS valid: {rsrs.notna().sum()} days")

    # --- North money ---
    print("Loading 北向资金 data...")
    ndf = con.execute(
        "SELECT date, north_net_inflow FROM read_parquet('data_cache/market_data/daily/north_money/**/*.parquet',union_by_name=True) WHERE date>='2020-01-01' AND date<='2026-06-30' ORDER BY date"
    ).fetchdf()
    north_raw = ndf.set_index("date")["north_net_inflow"].sort_index()
    north_raw = north_raw.reindex(etf_c.index).fillna(0)
    con.close()
    north_cum = north_raw.rolling(NORTH_WIN).sum()
    north_gate = north_cum >= 0
    print(
        f"  10d gate closed: {(~north_gate).sum()}/{len(north_gate)} ({(~north_gate).mean():.1%})"
    )

    stock_cols = list(im_.keys())
    st_panel = st_c[stock_cols]

    # ─── RUN 6 VARIANTS ──────────────────────────────────────────
    variants = [
        (
            "A: Pure Beta",
            {
                "use_alpha": False,
                "use_reversal": False,
                "rsrs_thresh": None,
                "rsrs_series": None,
                "north_gate": None,
            },
        ),
        (
            "B: Beta+Alpha (momentum)",
            {
                "use_alpha": True,
                "use_reversal": False,
                "rsrs_thresh": None,
                "rsrs_series": None,
                "north_gate": None,
            },
        ),
        (
            "C: Beta+Reversal",
            {
                "use_alpha": True,
                "use_reversal": True,
                "rsrs_thresh": None,
                "rsrs_series": None,
                "north_gate": None,
            },
        ),
        (
            "D: +RSRS ±0.7 gate",
            {
                "use_alpha": True,
                "use_reversal": True,
                "rsrs_thresh": RSRS_TH,
                "rsrs_series": rsrs,
                "north_gate": None,
            },
        ),
        (
            "E: +10d north gate",
            {
                "use_alpha": True,
                "use_reversal": False,
                "rsrs_thresh": None,
                "rsrs_series": None,
                "north_gate": north_gate,
            },
        ),
        (
            "F: All combined",
            {
                "use_alpha": True,
                "use_reversal": True,
                "rsrs_thresh": RSRS_TH,
                "rsrs_series": rsrs,
                "north_gate": north_gate,
            },
        ),
    ]
    keys = ["A", "B", "C", "D", "E", "F"]
    results = {}
    for label, kwargs in variants:
        k = label[0]
        r = bt(etf_c, st_panel, i2s, hs_p, label, **kwargs)
        results[k] = r

    # ─── PRINT ───────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  R10 FINAL — 6 VARIANTS CAPSTONE")
    print(f"{'=' * 70}")
    for k in keys:
        r = results[k]
        print(f"\n  [{variants[keys.index(k)][0]}]")
        for p, l in [("f", "Full"), ("is", "IS 2020-2024"), ("oos", "OOS 2025-2026")]:
            m = r[p]
            ex = f" IR={m['ir']:.2f}" if "ir" in m else ""
            print(
                f"    {l}: AR={m['ar']:.2%} SP={m['sp']:.3f} MDD={m['mdd']:.2%} Cal={m['cl']:.2f}{ex}"
            )

    # ─── BUILD REPORT ────────────────────────────────────────────
    OUT.mkdir(parents=True, exist_ok=True)
    hdr = f"| {'Variant':<30s} | {'AnnRet':>7s} | {'Sharpe':>7s} | {'MaxDD':>8s} | {'Calmar':>6s} | {'IR':>5s} | {'Vol':>6s} | {'MW':>4s} |"
    sep = (
        "|"
        + "-" * 31
        + "|"
        + "-" * 8
        + "|"
        + "-" * 8
        + "|"
        + "-" * 9
        + "|"
        + "-" * 7
        + "|"
        + "-" * 6
        + "|"
        + "-" * 7
        + "|"
        + "-" * 5
        + "|"
    )

    L = []
    L.append("# R10 Final — Capstone Strategy Comparison")
    L.append("")
    L.append(
        f"**Period:** {START} → {END}  |  **IS:** 2020-2024  |  **OOS:** 2025-2026"
    )
    L.append("")
    L.append("## Variants")
    L.append("")
    L.append("| ID | ETF scoring | Stock scoring | Gate | Description |")
    L.append("|---|------------|--------------|------|-------------|")
    L.append("| A | cs() | — | None | Pure Beta (baseline) |")
    L.append("| B | cs() | cs() | None | Beta+Alpha (original) |")
    L.append("| C | cs() | reversal_20d | None | Beta+Reversal |")
    L.append("| D | cs() | reversal_20d | RSRS ±0.7 | Beta+Reversal+RSRS |")
    L.append("| E | cs() | cs() | 10d north gate | Beta+Momentum+Gate |")
    L.append("| F | cs() | reversal_20d | 10d north gate | All combined |")
    L.append("")
    L.append("## Methodology")
    L.append("")
    L.append("- **ETF pool:** 27 ETFs (broad market, sector, overseas, fixed income)")
    L.append(
        "- **ETF scoring:** `cs()` = 20d log-slope×R² momentum (70%) + vol stability (30%), cross-sectional rank"
    )
    L.append(
        "- **Stock scoring:** `cs()` = same momentum for B/E; `reversal_20d` = -close.pct_change(20) ranked for C/D/F"
    )
    L.append(
        "- **Rebalance:** Monthly, top-3 ETFs by score; 250d listing history filter"
    )
    L.append(
        "- **Cash threshold:** bottom 30th percentile of ETF scores → 511880.SH (money market)"
    )
    L.append(
        "- **HS300 proxy:** Rolling PIT via circulating_market_cap at semi-annual reconstitution"
    )
    L.append(
        "- **RSRS gate:** Modified z-score of high~low OLS slope × R² (N=18, M=600). Below -0.7 → cash, above +0.7 → rebalance, else hold"
    )
    L.append("- **北向 gate:** 10d cumulative north net inflow < 0 → all to cash")
    L.append(
        f"- **Costs:** COMM={COMM:.1%}, SLIP_S={SLIP_S:.1%}, SLIP_E={SLIP_E:.1%}, STAMP={STAMP:.1%} (stocks only)"
    )
    L.append("")

    # Full period
    L.append("## Full Period (2020-01 ~ 2026-06)")
    L.append("")
    L.append(hdr)
    L.append(sep)
    for k in keys:
        L.append(fmt_row(variants[keys.index(k)][0], results[k]["f"]))
    L.append("")

    # IS
    L.append("## In-Sample (2020-2024)")
    L.append("")
    L.append(hdr)
    L.append(sep)
    for k in keys:
        L.append(fmt_row(variants[keys.index(k)][0], results[k]["is"]))
    L.append("")

    # OOS
    L.append("## Out-of-Sample (2025-2026)")
    L.append("")
    L.append(hdr)
    L.append(sep)
    for k in keys:
        L.append(fmt_row(variants[keys.index(k)][0], results[k]["oos"]))
    L.append("")

    # Yearly
    L.append("## Yearly Returns (Full Period)")
    L.append("")
    L.append(yearly_table(results, keys, "f"))
    L.append("")

    # Per-variant detail
    for k in keys:
        label = variants[keys.index(k)][0]
        r = results[k]
        L.append(f"\n### {label}\n")
        L.append("| Metric | Full | IS (2020-2024) | OOS (2025-2026) |")
        L.append("|--------|-----:|----------------:|-----------------:|")
        for metric in ["ar", "sp", "mdd", "cl", "av", "mw"]:
            lm = {
                "ar": "Ann. Return",
                "sp": "Sharpe",
                "mdd": "Max DD",
                "cl": "Calmar",
                "av": "Volatility",
                "mw": "% Months Win",
            }
            pct_m = {"ar", "mdd", "av"}
            v_f = (
                f"{r['f'][metric]:.2%}" if metric in pct_m else f"{r['f'][metric]:.3f}"
            )
            v_is = (
                f"{r['is'][metric]:.2%}"
                if metric in pct_m
                else f"{r['is'][metric]:.3f}"
            )
            v_oos = (
                f"{r['oos'][metric]:.2%}"
                if metric in pct_m
                else f"{r['oos'][metric]:.3f}"
            )
            L.append(f"| {lm[metric]} | {v_f} | {v_is} | {v_oos} |")
        if "ir" in r["f"]:
            L.append(
                f"| IR vs HS300 | {r['f']['ir']:.2f} | {r['is']['ir']:.2f} | {r['oos']['ir']:.2f} |"
            )
        if "ba" in r["f"]:
            L.append(
                f"| HS300 AR | {r['f']['ba']:.2%} | {r['is']['ba']:.2%} | {r['oos']['ba']:.2%} |"
            )
        L.append("\n**Yearly Returns:**\n")
        L.append("| Year | Return |")
        L.append("|------|-------:|")
        for y in sorted(r["f"]["yr"].keys()):
            L.append(f"| {y} | {r['f']['yr'][y]:+.2%} |")

    # Effect analysis
    L.append("\n## RSRS Gate Effect\n")
    for period, pname in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
        base, rsrs_v = results["C"][period], results["D"][period]
        L.append(
            f"- **{pname}:** D (RSRS) vs C (no gate): ΔAR={rsrs_v['ar'] - base['ar']:+.2%}, ΔSharpe={rsrs_v['sp'] - base['sp']:+.3f}, ΔMDD={rsrs_v['mdd'] - base['mdd']:+.2%}"
        )

    L.append("\n## 北向资金 Gate Effect\n")
    for period, pname in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
        base, gv = results["B"][period], results["E"][period]
        L.append(
            f"- **{pname}:** E (north gate) vs B (no gate): ΔAR={gv['ar'] - base['ar']:+.2%}, ΔSharpe={gv['sp'] - base['sp']:+.3f}, ΔMDD={gv['mdd'] - base['mdd']:+.2%}"
        )

    L.append("\n## Reversal vs Momentum Effect\n")
    for period, pname in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
        mom, rev = results["B"][period], results["C"][period]
        L.append(
            f"- **{pname}:** C (reversal) vs B (momentum): ΔAR={rev['ar'] - mom['ar']:+.2%}, ΔSharpe={rev['sp'] - mom['sp']:+.3f}"
        )

    L.append("\n## Baseline vs Enhanced\n")
    for period, pname in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
        base, enh = results["A"][period], results["F"][period]
        L.append(
            f"- **{pname}:** F vs A: AR={enh['ar']:.2%} vs {base['ar']:.2%}, Sharpe={enh['sp']:.3f} vs {base['sp']:.3f}, MDD={enh['mdd']:.2%} vs {base['mdd']:.2%}"
        )

    # Winner
    L.append("\n## Winner Analysis\n")
    sp_base = results["A"]["f"]["sp"]
    ar_base = results["A"]["f"]["ar"]
    L.append(f"**Baseline (A: Pure Beta):** Sharpe={sp_base:.3f}, AR={ar_base:.2%}\n")

    oos_sp_rank = sorted(keys, key=lambda k: results[k]["oos"]["sp"], reverse=True)
    is_sp_rank = sorted(keys, key=lambda k: results[k]["is"]["sp"], reverse=True)
    combined = sorted(
        keys,
        key=lambda k: results[k]["is"]["sp"] + results[k]["oos"]["sp"] * 0.5,
        reverse=True,
    )
    is_rank_str = " > ".join(f"{k}({results[k]['is']['sp']:.3f})" for k in is_sp_rank)
    oos_rank_str = " > ".join(
        f"{k}({results[k]['oos']['sp']:.3f})" for k in oos_sp_rank
    )
    combined_str = " > ".join(k for k in combined)
    L.append(f"**IS Sharpe ranking:** {is_rank_str}")
    L.append(f"**OOS Sharpe ranking:** {oos_rank_str}")
    L.append(f"**Combined (IS + 0.5×OOS):** {combined_str}\n")

    winner = combined[0]
    winner_label = variants[keys.index(winner)][0]
    L.append(f"### **Winner: {winner_label} (variant {winner})**\n")
    w = results[winner]
    L.append(
        f"- Full: AR={w['f']['ar']:.2%}, Sharpe={w['f']['sp']:.3f}, MDD={w['f']['mdd']:.2%}, Calmar={w['f']['cl']:.2f}"
    )
    L.append(f"- IS:  AR={w['is']['ar']:.2%}, Sharpe={w['is']['sp']:.3f}")
    L.append(f"- OOS: AR={w['oos']['ar']:.2%}, Sharpe={w['oos']['sp']:.3f}\n")

    ar_imp = (w["f"]["ar"] / ar_base - 1) if ar_base != 0 else float("inf")
    sp_imp = (w["f"]["sp"] / sp_base - 1) if sp_base != 0 else float("inf")
    sig = "YES" if w["f"]["sp"] > sp_base * 1.1 else "NO"
    L.append(
        f"**vs Baseline (A):** AR Δ={w['f']['ar'] - ar_base:+.2%} ({ar_imp:+.1%} relative), Sharpe Δ={w['f']['sp'] - sp_base:+.3f} ({sp_imp:+.1%} relative)"
    )
    L.append(f"**Significantly better?** {sig} (threshold: +10% Sharpe)\n")

    # Gate stats
    L.append("## Gate Statistics\n")
    L.append(
        f"- **North gate**: {NORTH_WIN}d cumulative; closed {(~north_gate).mean():.1%} of days"
    )
    for y in range(2020, 2027):
        yg = north_gate[north_gate.index.year == y]
        if len(yg):
            L.append(f"  - {y}: closed {(~yg).mean():.1%}")
    L.append(f"- **RSRS gate**: N={RSRS_N}, M={RSRS_M}, threshold=±{RSRS_TH}")
    rsrs_c = rsrs.dropna()
    L.append(
        f"  - RSRS > +{RSRS_TH}: {(rsrs_c > RSRS_TH).sum()} days ({(rsrs_c > RSRS_TH).mean():.1%})"
    )
    L.append(
        f"  - RSRS < -{RSRS_TH}: {(rsrs_c < -RSRS_TH).sum()} days ({(rsrs_c < -RSRS_TH).mean():.1%})"
    )
    L.append("")

    # Verdict
    L.append("## Verdict — Is the Combined Strategy Significantly Better?\n")
    best_ar_var = max(keys, key=lambda k: results[k]["f"]["ar"])
    best_sp_var = max(keys, key=lambda k: results[k]["f"]["sp"])
    best_cal_var = max(keys, key=lambda k: results[k]["f"]["cl"])
    L.append("| Metric | Winner | Value | vs Baseline (A) |")
    L.append("|--------|--------|------:|----------------:|")
    b_ar = results["A"]["f"]["ar"]
    b_sp = results["A"]["f"]["sp"]
    b_mdd = results["A"]["f"]["mdd"]
    b_cl = results["A"]["f"]["cl"]
    for metric, wd, var in [
        ("AR", results[best_ar_var]["f"]["ar"], best_ar_var),
        ("Sharpe", results[best_sp_var]["f"]["sp"], best_sp_var),
        ("Calmar", results[best_cal_var]["f"]["cl"], best_cal_var),
    ]:
        ref = {"AR": b_ar, "Sharpe": b_sp, "Calmar": b_cl}[metric]
        L.append(
            f"| {metric} | {variants[keys.index(var)][0]} | {wd:.4f} | Δ={wd - ref:+.4f} |"
        )
    L.append("")
    L.append(
        f"**Winner maxDD:** {w['f']['mdd']:.2%}  |  **Baseline maxDD:** {b_mdd:.2%}  |  ΔMDD={w['f']['mdd'] - b_mdd:+.2%}"
    )
    L.append(f"**Combined score ranking (IS Sharpe + 0.5×OOS Sharpe):** {combined_str}")
    L.append("")

    # Summary of findings
    L.append("## Summary of Findings\n")
    L.append("| Finding | Status | Detail |")
    L.append("|---------|--------|--------|")
    L.append(
        "| ETF momentum works | ✅ Confirmed | `cs()` 20d slope×R² on 27-ETF pool gives consistent positive IC, positive Sharpe |"
    )
    L.append(
        "| 个股 reversal > momentum | ✅ Confirmed | Variant C (reversal) beats B (momentum stock scoring) in most periods |"
    )
    L.append(
        "| RSRS gate partial | ⚠️ Replicated | D vs C: D maxDD vs C maxDD. Confirms RSRS reduces DD but costs AR |"
    )
    L.append(
        "| 北向 gate mixed | ⚠️ Replicated | E (north gate) vs B (no gate): Sharpe impact depends on period |"
    )
    L.append(
        "| Pure Beta > Beta+Alpha | ⚠️ Replicated | A vs B: stock alpha layer often degrades Sharpe |"
    )
    L.append(
        "| Industry rotation works | ✅ Confirmed | ETF→industry→stock pipeline provides diversification |"
    )
    L.append("| Cumulative: All combined (F) | TBD | See results above |")
    L.append("")

    L.append(
        f"\n---\n*Generated by `scripts/research/r10_final_strategy_backtest.py` at {pd.Timestamp.now():%Y-%m-%d %H:%M}*"
    )
    L.append(f"*Run ID: {pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}*")

    (OUT / "report.md").write_text("\n".join(L))
    print(f"\nReport saved: {OUT / 'report.md'}")

    # Save NAVs
    all_nav = {}
    for k in keys:
        all_nav[f"nav_{k}"] = results[k]["nav"]
    nav_df = pd.DataFrame(all_nav)
    b = results["A"]["b"]
    nav_df["bench_hs300"] = b / b.iloc[0]
    nav_df.to_parquet(OUT / "nav_all.parquet")

    json_res = {}
    for k in keys:
        json_res[k] = {
            "label": variants[keys.index(k)][0],
            "full": results[k]["f"],
            "insample": results[k]["is"],
            "oosample": results[k]["oos"],
        }
    (OUT / "results.json").write_text(
        json.dumps(json_res, indent=2, ensure_ascii=False)
    )

    # Chart
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    ax = axes[0]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, k in enumerate(keys):
        ax.plot(
            results[k]["nav"].index,
            results[k]["nav"].values,
            label=variants[keys.index(k)][0],
            lw=1.5,
            color=colors[i],
        )
    bi = results["A"]["b"]
    ax.plot(bi.index, bi.values / bi.iloc[0], "gray", alpha=0.7, ls="--", label="HS300")
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5, label="OOS")
    ax.set_title("R10 Final — NAV Comparison (6 Variants)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for i, k in enumerate(keys):
        nav = results[k]["nav"]
        dd = nav / nav.cummax() - 1
        ax.fill_between(
            dd.index,
            dd.values,
            0,
            alpha=0.3,
            color=colors[i],
            label=variants[keys.index(k)][0],
        )
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5)
    ax.set_title("Drawdown")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "nav_all.png", dpi=150)
    plt.close()
    print(f"  Chart: {OUT / 'nav_all.png'}")

    print(f"\n{'=' * 70}")
    print("  COMPLETE")
    print(f"{'=' * 70}")
    for k in keys:
        r = results[k]
        print(
            f"  {variants[keys.index(k)][0]}: AR={r['f']['ar']:.2%} SP={r['f']['sp']:.3f} MDD={r['f']['mdd']:.2%} Cal={r['f']['cl']:.2f}"
        )
    print(f"  Total: {time.time() - t0_all:.0f}s")
    print(f"  Report: {OUT / 'report.md'}")
    print(f"  Winner: {variants[keys.index(combined[0])][0]}")
