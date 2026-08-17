#!/usr/bin/env python3
"""R7: ETF momentum + stock reversal (window scan).

Strategy C from P15 (ETF momentum + stock pick within chosen industries),
but with REVERSAL for stock layer instead of momentum.

Tests 4 stock scoring variants:
  A: 20d momentum (slope×R²) — baseline
  B: 20d reversal  (-close.pct_change(20))
  C: 10d reversal  (-close.pct_change(10))
  D:  5d reversal  (-close.pct_change(5))

ETF layer (unchanged): 20d slope×R² momentum + vol ranking, top-2 ETFs
Stock layer: top-5 per industry (top-20 for broad ETFs), ranked by stock score

Period: 2020-01-01 to 2026-06-30
Cost: COMM=0.05%, SLIP_S=0.1%, SLIP_E=0.03%, STAMP=0.05%
"""

from __future__ import annotations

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
BN, AN, BRD = 3, 5, 20  # BN=top ETF, AN=stocks per industry, BRD=broad basket
CASH_P = 0.3
VPW = 0.3
MIN_I = 3
FREQ = "ME"
CASH_C = "511880.SH"
OUT = Path("data_cache/temp/reports/r7_etf_stock_reversal")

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


def momentum_slope(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def etf_composite_score(close, w=20):
    m = close.rolling(w).apply(momentum_slope, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * v


def stock_momentum_score(close, w=20):
    m = close.rolling(w).apply(momentum_slope, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * (1 - v)


def stock_reversal_score(close, w):
    ret = close.pct_change(w)
    r = (-ret).rank(axis=1, pct=True).fillna(0)
    v = (
        np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
        if w <= 20
        else np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
    )
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * r + VPW * (1 - v)


def metrics(nav, bench=None):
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
    result = {
        "ar": round(ar, 4),
        "sp": round(sp, 4),
        "mdd": round(mdd, 4),
        "cl": round(cl, 4),
        "av": round(av, 4),
        "mw": round(mw, 4),
    }
    if bench is not None:
        bi = r.index.intersection(bench.index)
        ex = r.loc[bi] - bench.pct_change().dropna().loc[bi]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(r)) - 1
        result["ir"] = round(ir, 4)
        result["ba"] = round(ba, 4)
    yret = {}
    yr_win = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    ym = (1 + r).resample("ME").prod() - 1
    for y in sorted(ym.index.year.unique()):
        ym_y = ym[ym.index.year == y]
        if len(ym_y):
            yr_win[str(y)] = round(float((ym_y > 0).mean()), 4)
    result["yr"] = yret
    result["yr_win"] = yr_win
    return result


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


def backtest(etf_c, st_c, i2s, hs_p, name, stock_scorer=None, use_stocks=True):
    t0 = time.time()
    print(f"\n  [{name}] ...")

    etf_scores = etf_composite_score(etf_c)

    stock_scores = None
    if (
        use_stocks
        and stock_scorer is not None
        and st_c is not None
        and st_c.shape[1] > 0
    ):
        stock_scores = stock_scorer(st_c)
        hist = st_c.apply(lambda c: c.notna().cumsum())
        active = hist.ge(250)
        active_aligned = active.reindex(etf_c.index, method="ffill").fillna(False)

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
    return {
        "full": full,
        "is": metrics(nav[in_], bench[in_] if bench[in_].sum() > 0 else None),
        "oos": metrics(nav[out_], bench[out_] if bench[out_].sum() > 0 else None),
        "nav": nav,
        "bench": bench,
    }


def fmt_table(name, m):
    ir_str = f"{m['ir']:.2f}" if "ir" in m else "-"
    return (
        f"| {name:20s} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | "
        f"{m['cl']:.2f} | {m['mw']:.0%} | {ir_str} |"
    )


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

    variants = {
        "A: 20d momentum (baseline)": lambda c: stock_momentum_score(c, 20),
        "B: 20d reversal": lambda c: stock_reversal_score(c, 20),
        "C: 10d reversal": lambda c: stock_reversal_score(c, 10),
        "D:  5d reversal": lambda c: stock_reversal_score(c, 5),
    }

    results = {}
    for name, scorer in variants.items():
        r = backtest(
            etf_c, st_ind, i2s, hs_p, name, stock_scorer=scorer, use_stocks=True
        )
        results[name] = r
        print(f"\n{'=' * 60}\n  {name}\n{'=' * 60}")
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

    lines = []
    lines.append("# R7: ETF Momentum + Stock Reversal (Window Scan)\n")
    lines.append(
        f"**Period**: {START} ~ {END}  |  **Rebalance**: Monthly  |  "
        f"**Run**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )
    lines.append("## Background\n")
    lines.append(
        "P15 found composite strategy C (ETF momentum + stock pick within chosen industries) "
        "gave +17.32% AR / 0.642 Sharpe — but used momentum for both layers. "
        "This test keeps the ETF momentum layer unchanged "
        "and tests **reversal** for the stock layer at 3 windows.\n"
    )
    lines.append("## Strategy Design\n")
    lines.append("| Component | Detail |")
    lines.append("|-----------|--------|")
    lines.append(
        "| **ETF universe** | 27 ETFs (broad, industry, international, fixed-income) |"
    )
    lines.append("| **ETF scoring** | 20d log-slope × R² momentum + vol ranking |")
    lines.append("| **ETF selection** | Top-2 by composite score |")
    lines.append(
        "| **Stock universe** | HS300 PIT proxy, filtered by ETF industry mapping |"
    )
    lines.append("| **Stock selection** | Top-5 per industry (top-20 for broad ETFs) |")
    lines.append("| **Cash gate** | Top ETF score < 30th percentile → 100% cash |")
    lines.append("| **Rebalance** | Monthly |")
    lines.append("| **Weighting** | Equal weight across all positions |")
    lines.append("")
    lines.append("## Variant Definitions\n")
    lines.append("| Variant | Stock Score | Rationale |")
    lines.append("|---------|-------------|----------|")
    lines.append(
        "| **A** (baseline) | 20d momentum (slope×R² + vol) | Same as ETF layer, matches P15 C |"
    )
    lines.append(
        "| **B** | 20d reversal (-close.pct_change(20) + vol) | Standard monthly reversal |"
    )
    lines.append(
        "| **C** | 10d reversal (-close.pct_change(10) + vol) | Semi-monthly reversal |"
    )
    lines.append(
        "| **D** | 5d reversal (-close.pct_change(5) + vol) | Ultra-short weekly reversal |"
    )
    lines.append("")
    lines.append("## Cost Model\n")
    lines.append("| Component | Stocks | ETF |")
    lines.append("|-----------|--------|-----|")
    lines.append(f"| Commission | {COMM:.2%} | {COMM:.2%} |")
    lines.append(f"| Slippage | {SLIP_S:.2%} | {SLIP_E:.2%} |")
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
        lines.append(fmt_table(name, r["full"]))
    lines.append("")

    lines.append("## IS (2020-2024) vs OOS (2025-2026)\n")
    lines.append(
        "| Variant | Period | Ann. Return | Sharpe | MDD | Calmar | Win Rate | IR |"
    )
    lines.append(
        "|---------|--------|:----------:|:-----:|:---:|:------:|:--------:|:--:|"
    )
    for name, r in results.items():
        lines.append(fmt_table(f"{name} (IS)", r["is"]))
        lines.append(fmt_table(f"{name} (OOS)", r["oos"]))
    lines.append("")

    lines.append("## Year-by-Year Returns\n")
    all_years = sorted(set().union(*(r["full"]["yr"].keys() for r in results.values())))
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name, r in results.items():
        yr_vals = [f"{r['full']['yr'].get(y, 0):.2%}" for y in all_years]
        lines.append(f"| {name:20s} | {' | '.join(yr_vals)} |")
    lines.append("")

    lines.append("## Monthly Win Rate by Year\n")
    lines.append(f"| Variant | {' | '.join(all_years)} |")
    lines.append(f"|---------|{':|'.join('---' for _ in all_years)}:|")
    for name, r in results.items():
        yr_vals = [f"{r['full']['yr_win'].get(y, 0):.0%}" for y in all_years]
        lines.append(f"| {name:20s} | {' | '.join(yr_vals)} |")
    lines.append("")

    lines.append("## Summary\n")
    a = results["A: 20d momentum (baseline)"]["full"]
    b = results["B: 20d reversal"]["full"]
    c = results["C: 10d reversal"]["full"]
    d = results["D:  5d reversal"]["full"]

    by_ar = sorted(
        [("A (20d mom)", a), ("B (20d rev)", b), ("C (10d rev)", c), ("D (5d rev)", d)],
        key=lambda x: x[1]["ar"],
        reverse=True,
    )
    by_sp = sorted(
        [("A (20d mom)", a), ("B (20d rev)", b), ("C (10d rev)", c), ("D (5d rev)", d)],
        key=lambda x: x[1]["sp"],
        reverse=True,
    )

    ar_r = " > ".join(f"{v[0]}({v[1]['ar']:.2%})" for v in by_ar)
    sp_r = " > ".join(f"{v[0]}({v[1]['sp']:.2f})" for v in by_sp)

    lines.append(f"- **AR ranking**: {ar_r}")
    lines.append(f"- **Sharpe ranking**: {sp_r}")
    lines.append(f"- **Best AR**: {by_ar[0][0]} ({by_ar[0][1]['ar']:.2%})")
    lines.append(f"- **Best Sharpe**: {by_sp[0][0]} ({by_sp[0][1]['sp']:.2f})")
    lines.append(
        f"- **Best MDD**: {min([('A', a), ('B', b), ('C', c), ('D', d)], key=lambda x: abs(x[1]['mdd']))[0]} "
        f"({min([('A', a), ('B', b), ('C', c), ('D', d)], key=lambda x: abs(x[1]['mdd']))[1]['mdd']:.2%})"
    )

    as_list = [("A", a), ("B", b), ("C", c), ("D", d)]
    beats = [(v, m["ar"]) for v, m in as_list if m["ar"] > a["ar"]]
    if beats:
        lines.append(
            "- ✅ Variants beating baseline: "
            + ", ".join(f"{v}(+{m - a['ar']:.2%})" for v, m in beats)
        )
    else:
        lines.append(f"- ❌ No variant beats baseline ({a['ar']:.2%})")
    lines.append("")

    oos_best = sorted(
        [
            ("A", results["A: 20d momentum (baseline)"]["is"]),
            ("B", results["B: 20d reversal"]["is"]),
            ("C", results["C: 10d reversal"]["is"]),
            ("D", results["D:  5d reversal"]["is"]),
        ],
        key=lambda x: x[1]["ar"],
        reverse=True,
    )
    lines.append("### Key Findings\n")

    rev_20 = b["ar"] - a["ar"]
    rev_10 = c["ar"] - a["ar"]
    rev_5 = d["ar"] - a["ar"]

    if rev_20 > 0:
        lines.append(f"- ✅ **20d reversal beats momentum by {rev_20:.2%} AR**")
    else:
        lines.append(
            f"- ❌ **20d reversal underperforms momentum by {abs(rev_20):.2%} AR**"
        )
    if rev_10 > 0:
        lines.append(f"- ✅ **10d reversal beats momentum by {rev_10:.2%} AR**")
    else:
        lines.append(
            f"- ❌ **10d reversal underperforms momentum by {abs(rev_10):.2%} AR**"
        )
    if rev_5 > 0:
        lines.append(f"- ✅ **5d reversal beats momentum by {rev_5:.2%} AR**")
    else:
        lines.append(
            f"- ❌ **5d reversal underperforms momentum by {abs(rev_5):.2%} AR**"
        )

    rev_vals = [(20, b["ar"]), (10, c["ar"]), (5, d["ar"])]
    rev_vals.sort(key=lambda x: x[1], reverse=True)
    lines.append(
        f"- **Optimal reversal window**: {rev_vals[0][0]}d ({rev_vals[0][1]:.2%} AR)"
    )
    lines.append("")

    lines.append("### Conclusion\n")
    best_idx = max(enumerate([a, b, c, d]), key=lambda x: x[1]["ar"])
    best_labels = [
        "A (20d momentum)",
        "B (20d reversal)",
        "C (10d reversal)",
        "D (5d reversal)",
    ]
    lines.append(
        f"**Best variant**: {best_labels[best_idx[0]]} — {best_idx[1]['ar']:.2%} AR, "
        f"{best_idx[1]['sp']:.2f} Sharpe, {best_idx[1]['mdd']:.2%} MDD"
    )
    lines.append("")
    lines.append(f"*Generated in {total_time:.0f}s*")

    report = "\n".join(lines)
    rp = OUT / "report.md"
    with open(rp, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {rp}")
    print(report)


if __name__ == "__main__":
    run()
