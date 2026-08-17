#!/usr/bin/env python3
"""r10 Final v4 Strategy — 6 variants comparison.

Copies v3_final.py infrastructure, then adds:
  1. 北向资金 gate (3d cumulative net inflow)
  2. Reversal stock scoring (-close.pct_change(20)) for Alpha layer
  3. Runs 6 variants A-F as specified

Output: data_cache/temp/reports/r10_final_v4/report.md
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
OUT = Path("data_cache/temp/reports/r10_final_v4")
NORTH_DAYS = 3  # gate window
REV_WIN = 20  # reversal window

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


def compute_reversal(close, w=REV_WIN):
    """Reversal: negative N-d return = higher score. Percentile-ranked."""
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


def bt(etf_c, st_c, i2s, hs_p, name, use_a=True, use_reversal=False, north_gate=None):
    """Run backtest.

    Args:
        north_gate: pd.Series[bool] indexed by date. False = gate closed (all to cash).
    """
    t0 = time.time()
    print(f"\n  [{name}] ...")
    es = cs(etf_c)

    # Stock scoring
    if use_a:
        ss = compute_reversal(st_c) if use_reversal else cs(st_c)
    else:
        ss = None

    if use_a and ss is not None:
        hist = st_c.apply(lambda c: c.notna().cumsum())
        act = hist.ge(250)
        act_a = act.reindex(etf_c.index, method="ffill").fillna(False)

    b = etf_c["510300.SH"] / etf_c["510300.SH"].iloc[0]
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    pos = []
    ec = set(etf_c.columns)
    sc = set(st_c.columns) if use_a else set()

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
        if t not in rd:
            continue

        # --- North gate check (before any rebalance) ---
        if north_gate is not None:
            gate_open = north_gate.loc[t] if t in north_gate.index else True
            if not gate_open:
                pos = [(CASH_C, 1.0)]
                nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
                continue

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
                            not use_a
                            or (use_a and s in act_a.columns and act_a.loc[y, s])
                        )
                    ]
                    if len(si) < MIN_I:
                        continue
                    if not use_a:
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
                        not use_a or (use_a and s in act_a.columns and act_a.loc[y, s])
                    )
                ]
                if not ca:
                    np_.append((e, ew))
                    continue
                if not use_a:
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
                        not use_a or (use_a and s in act_a.columns and act_a.loc[y, s])
                    )
                ]
                if len(si) < MIN_I or not use_a:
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
        sl = SLIP_S if use_a else SLIP_E
        c = COMM * 2 + sl * 2 + (STAMP if has_ss else 0)
        nav.iloc[i] *= max(0.80, 1 - c)
        pos = np_
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")
    print(f"    Done [{time.time() - t0:.1f}s]")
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


# ─── REPORT HELPERS ──────────────────────────────────────────────


def fmt_row(label, m):
    ir = f"{m.get('ir', 0):.2f}" if "ir" in m else "—"
    return f"| {label:<30s} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | {m['cl']:.2f} | {ir} | {m['av']:.2%} | {m['mw']:.0%} |"


def met_to_dict(results, keys):
    """Build nested dict for report."""
    d = {}
    for k in keys:
        r = results[k]
        d[k] = {"full": r["f"], "is": r["is"], "oos": r["oos"]}
    return d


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


if __name__ == "__main__":
    t0_all = time.time()
    con = duckdb.connect()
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

    # --- Load north money data ---
    print("Loading 北向资金 data...")
    ndf = con.execute(
        "SELECT date, north_net_inflow FROM read_parquet('data_cache/market_data/daily/north_money/**/*.parquet',union_by_name=True) "
        "WHERE date>='2020-01-01' AND date<='2026-06-30' ORDER BY date"
    ).fetchdf()
    north_raw = ndf.set_index("date")["north_net_inflow"].sort_index()
    north_raw = north_raw.reindex(etf_c.index).fillna(0)
    del ndf
    con.close()
    print(f"  北向资金: {len(north_raw)} days")

    # Build north gate (3d cumulative)
    north_cum = north_raw.rolling(NORTH_DAYS).sum()
    north_gate = north_cum >= 0
    print(
        f"  3d gate closed: {(~north_gate).sum()}/{len(north_gate)} ({(~north_gate).mean():.1%})"
    )

    stock_cols = list(im_.keys())
    st_panel = st_c[stock_cols]

    # ─── RUN 6 VARIANTS ──────────────────────────────────────────
    configs = [
        (
            "A: Pure Beta (baseline)",
            {"use_a": False, "use_reversal": False, "north_gate": None},
        ),
        (
            "B: Beta+Alpha (momentum)",
            {"use_a": True, "use_reversal": False, "north_gate": None},
        ),
        (
            "C: Pure Beta + north gate",
            {"use_a": False, "use_reversal": False, "north_gate": north_gate},
        ),
        (
            "D: Beta+Alpha + north gate",
            {"use_a": True, "use_reversal": False, "north_gate": north_gate},
        ),
        (
            "E: Beta+Reversal stock",
            {"use_a": True, "use_reversal": True, "north_gate": None},
        ),
        (
            "F: Beta+Reversal + north gate",
            {"use_a": True, "use_reversal": True, "north_gate": north_gate},
        ),
    ]
    # ensure same length. Use "A","B","C","D","E","F" as keys
    keys = ["A", "B", "C", "D", "E", "F"]
    results = {}
    for label, kwargs in configs:
        k = label[0]
        r = bt(etf_c, st_panel, i2s, hs_p, label, **kwargs)
        results[k] = r

    # ─── PRINT RESULTS ───────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  R10 FINAL V4 — 6 VARIANTS COMPARISON")
    print(f"{'=' * 70}")
    for k in keys:
        r = results[k]
        print(f"\n  [{configs[keys.index(k)][0]}]")
        for p, l in [("f", "Full"), ("is", "IS 2020-2024"), ("oos", "OOS 2025-2026")]:
            m = r[p]
            ex = f" IR={m['ir']:.2f}" if "ir" in m else ""
            print(
                f"    {l}: AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} Cal={m['cl']:.2f}{ex}"
            )

    # ─── GENERATE REPORT ─────────────────────────────────────────
    OUT.mkdir(parents=True, exist_ok=True)

    header = f"| {'Variant':<30s} | {'AnnRet':>7s} | {'Sharpe':>6s} | {'MaxDD':>8s} | {'Calmar':>6s} | {'IR':>5s} | {'Vol':>6s} | {'MW':>4s} |"
    sep = (
        "|"
        + "-" * 31
        + "|"
        + "-" * 8
        + "|"
        + "-" * 7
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

    report_lines = []
    report_lines.append("# R10 Final v4 — Strategy Comparison")
    report_lines.append("")
    report_lines.append(
        f"**Period:** {START} → {END}  |  **IS:** 2020-2024  |  **OOS:** 2025-2026"
    )
    report_lines.append("")
    report_lines.append("## Methodology")
    report_lines.append("")
    report_lines.append(
        "- **ETF pool:** 27 ETFs (broad market, sector, overseas, fixed income)"
    )
    report_lines.append(
        "- **ETF scoring:** `cs()` = momentum × R² of log-price regression (20d) + vol penalty (30% weight)"
    )
    report_lines.append(
        "- **Stock scoring (Alpha layer):** momentum `cs()` OR reversal `-close.pct_change(20)` by variant"
    )
    report_lines.append(
        "- **Rebalance:** Monthly end-of-month, equal-weight top-3 ETFs; stock alpha allocated per industry"
    )
    report_lines.append(
        "- **北向 gate:** 3d cumulative north net inflow ≥ 0 = gate open; < 0 = all to 511880.SH (money market)"
    )
    report_lines.append(
        f"- **Costs:** commission {COMM:.1%} + stock slippage {SLIP_S:.1%} / ETF slippage {SLIP_E:.1%} + stamp {STAMP:.1%} (stocks only)"
    )
    report_lines.append(
        "- **HS300 proxy:** Rolling PIT composition via `circulating_market_cap` at semi-annual reconstitution dates"
    )
    report_lines.append("")

    # Summary table
    report_lines.append("## Full Period (2020-01 ~ 2026-06)")
    report_lines.append("")
    report_lines.append(header)
    report_lines.append(sep)
    for k in keys:
        report_lines.append(fmt_row(configs[keys.index(k)][0], results[k]["f"]))
    report_lines.append("")

    # IS
    report_lines.append("## In-Sample (2020-2024)")
    report_lines.append("")
    report_lines.append(header)
    report_lines.append(sep)
    for k in keys:
        report_lines.append(fmt_row(configs[keys.index(k)][0], results[k]["is"]))
    report_lines.append("")

    # OOS
    report_lines.append("## Out-of-Sample (2025-2026)")
    report_lines.append("")
    report_lines.append(header)
    report_lines.append(sep)
    for k in keys:
        report_lines.append(fmt_row(configs[keys.index(k)][0], results[k]["oos"]))
    report_lines.append("")

    # Yearly
    report_lines.append("## Yearly Returns (Full Period)")
    report_lines.append("")
    report_lines.append(yearly_table(results, keys, "f"))
    report_lines.append("")

    # Detailed per-variant
    for k in keys:
        label = configs[keys.index(k)][0]
        r = results[k]
        lines = [f"\n### {label}\n"]
        lines.append("| Metric | Full | IS (2020-2024) | OOS (2025-2026) |")
        lines.append("|--------|-----:|----------------:|-----------------:|")
        for metric in ["ar", "sp", "mdd", "cl", "av", "mw"]:
            labels_map = {
                "ar": "Ann. Return",
                "sp": "Sharpe",
                "mdd": "Max DD",
                "cl": "Calmar",
                "av": "Volatility",
                "mw": "% Months Win",
            }
            pct_m = {"ar", "mdd", "av"}
            v_f = (
                f"{r['f'][metric]:.2%}" if metric in pct_m else f"{r['f'][metric]:.2f}"
            )
            v_is = (
                f"{r['is'][metric]:.2%}"
                if metric in pct_m
                else f"{r['is'][metric]:.2f}"
            )
            v_oos = (
                f"{r['oos'][metric]:.2%}"
                if metric in pct_m
                else f"{r['oos'][metric]:.2f}"
            )
            lines.append(f"| {labels_map[metric]} | {v_f} | {v_is} | {v_oos} |")
        if "ir" in r["f"]:
            lines.append(
                f"| IR vs HS300 | {r['f']['ir']:.2f} | {r['is']['ir']:.2f} | {r['oos']['ir']:.2f} |"
            )
        if "ba" in r["f"]:
            lines.append(
                f"| HS300 AR | {r['f']['ba']:.2%} | {r['is']['ba']:.2%} | {r['oos']['ba']:.2%} |"
            )
        # yearly
        lines.append("\n**Yearly Returns:**\n")
        lines.append("| Year | Return |")
        lines.append("|------|-------:|")
        for y in sorted(r["f"]["yr"].keys()):
            lines.append(f"| {y} | {r['f']['yr'][y]:+.2%} |")
        report_lines.append("\n".join(lines))

    # Winner analysis
    report_lines.append("\n## Winner Analysis\n")
    sp_base = results["A"]["f"]["sp"]
    ar_base = results["A"]["f"]["ar"]
    report_lines.append(
        f"**Baseline (A: Pure Beta):** Sharpe={sp_base:.2f}, AR={ar_base:.2%}"
    )
    report_lines.append("")

    best_sp = max(results[k]["f"]["sp"] for k in keys)
    best_k = max(keys, key=lambda k: results[k]["f"]["sp"])
    best_label = configs[keys.index(best_k)][0]
    report_lines.append(f"**Best by Sharpe:** {best_label} (Sharpe={best_sp:.2f})")
    report_lines.append("")

    best_ar_all = max(results[k]["f"]["ar"] for k in keys)
    best_ar_k = max(keys, key=lambda k: results[k]["f"]["ar"])
    best_ar_label = configs[keys.index(best_ar_k)][0]
    report_lines.append(
        f"**Best by Ann. Return:** {best_ar_label} (AR={best_ar_all:.2%})"
    )
    report_lines.append("")

    best_oos = max(results[k]["oos"]["sp"] for k in keys)
    best_oos_k = max(keys, key=lambda k: results[k]["oos"]["sp"])
    best_oos_label = configs[keys.index(best_oos_k)][0]
    report_lines.append(
        f"**Best OOS Sharpe:** {best_oos_label} (OOS Sharpe={best_oos:.2f})"
    )
    report_lines.append("")

    # Significance test
    for k in keys[1:]:
        r = results[k]
        ir = r["f"].get("ir", 0)
        report_lines.append(f"- {configs[keys.index(k)][0]}: IR vs HS300 = {ir:.2f}")

    # Gate effect
    report_lines.append("\n## 北向资金 Gate Effect\n")
    for k in ["C", "D", "F"]:
        has_gate = results[k]
        counterpart = {"C": "A", "D": "B", "F": "E"}
        ck = counterpart[k]
        no_gate = results[ck]
        for period, pname in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
            delta_sp = has_gate[period]["sp"] - no_gate[period]["sp"]
            delta_ar = has_gate[period]["ar"] - no_gate[period]["ar"]
            report_lines.append(
                f"- **{configs[keys.index(k)][0]}** vs {configs[keys.index(ck)][0]} ({pname}): "
                f"ΔSharpe={delta_sp:+.2f}, ΔAR={delta_ar:+.2%}"
            )

    report_lines.append("\n## Reversal Effect\n")
    for k in ["E", "F"]:
        counterpart = {"E": "B", "F": "D"}
        ck = counterpart[k]
        rev = results[k]
        mom = results[ck]
        for period, pname in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
            delta_sp = rev[period]["sp"] - mom[period]["sp"]
            delta_ar = rev[period]["ar"] - mom[period]["ar"]
            report_lines.append(
                f"- **{configs[keys.index(k)][0]}** vs {configs[keys.index(ck)][0]} ({pname}): "
                f"ΔSharpe={delta_sp:+.2f}, ΔAR={delta_ar:+.2%}"
            )

    # Conclusion
    report_lines.append("\n## Recommendation\n")

    # Use IS and OOS jointly
    oos_sp_rank = sorted(keys, key=lambda k: results[k]["oos"]["sp"], reverse=True)
    is_sp_rank = sorted(keys, key=lambda k: results[k]["is"]["sp"], reverse=True)
    combined = sorted(
        keys,
        key=lambda k: results[k]["is"]["sp"] + results[k]["oos"]["sp"] * 0.5,
        reverse=True,
    )
    is_rank_str = " > ".join(f"{k}({results[k]['is']['sp']:.2f})" for k in is_sp_rank)
    oos_rank_str = " > ".join(
        f"{k}({results[k]['oos']['sp']:.2f})" for k in oos_sp_rank
    )
    combined_str = " > ".join(k for k in combined)
    report_lines.append(f"**IS Sharpe ranking:** {is_rank_str}")
    report_lines.append(f"**OOS Sharpe ranking:** {oos_rank_str}")
    report_lines.append(f"**Combined score (IS + 0.5×OOS):** {combined_str}")
    winner = combined[0]
    winner_label = configs[keys.index(winner)][0]
    report_lines.append("")
    report_lines.append(f"### **Winner: {winner_label} (variant {winner})**")
    report_lines.append("")
    w_results = results[winner]
    report_lines.append(
        f"- Full: AR={w_results['f']['ar']:.2%}, Sharpe={w_results['f']['sp']:.2f}, MDD={w_results['f']['mdd']:.2%}, Calmar={w_results['f']['cl']:.2f}"
    )
    report_lines.append(
        f"- IS (2020-2024): AR={w_results['is']['ar']:.2%}, Sharpe={w_results['is']['sp']:.2f}"
    )
    report_lines.append(
        f"- OOS (2025-2026): AR={w_results['oos']['ar']:.2%}, Sharpe={w_results['oos']['sp']:.2f}"
    )

    base_ar_best = results["A"]["f"]["ar"]
    winner_ar = w_results["f"]["ar"]
    winner_sp = w_results["f"]["sp"]
    ar_improvement = winner_ar / base_ar_best - 1 if base_ar_best != 0 else float("inf")
    sp_improvement = winner_sp / sp_base - 1 if sp_base != 0 else float("inf")
    is_sig = "YES" if winner_sp > sp_base * 1.1 else "NO"
    report_lines.append("")
    report_lines.append(
        f"**vs Baseline (A):** AR {ar_improvement:+.1%}, Sharpe {sp_improvement:+.1%}"
    )
    report_lines.append(
        f"**Significantly better than baseline?** {is_sig} (threshold: +10% Sharpe)"
    )

    # Gate stats
    report_lines.append("\n## Gate Statistics\n")
    report_lines.append(f"- Window: {NORTH_DAYS}d cumulative north net inflow")
    gate_closed_pct = (~north_gate).mean()
    report_lines.append(f"- Gate closed {gate_closed_pct:.1%} of trading days")
    for y in range(2020, 2027):
        yg = north_gate[north_gate.index.year == y]
        if len(yg) == 0:
            continue
        yc = (~yg).mean()
        report_lines.append(f"  - {y}: closed {yc:.1%}")
    report_lines.append(
        f"\n- When gate closes, all positions → {CASH_C} (money market)"
    )

    report_lines.append(
        f"\n---\n*Generated by `scripts/research/r10_final_v4_strategy.py` at {pd.Timestamp.now():%Y-%m-%d %H:%M}*"
    )

    (OUT / "report.md").write_text("\n".join(report_lines))
    print(f"\nReport saved: {OUT / 'report.md'}")

    # Save nav series and JSON results
    all_nav = {}
    for k in keys:
        label = configs[keys.index(k)][0]
        all_nav[f"nav_{k}"] = results[k]["nav"]
    nav_df = pd.DataFrame(all_nav)
    b = results["A"]["b"]
    nav_df["bench_hs300"] = b / b.iloc[0]
    nav_df.to_parquet(OUT / "nav_all.parquet")

    json_results = {}
    for k in keys:
        label = configs[keys.index(k)][0]
        json_results[k] = {
            "label": label,
            "full": results[k]["f"],
            "insample": results[k]["is"],
            "oosample": results[k]["oos"],
        }
    (OUT / "results.json").write_text(
        json.dumps(json_results, indent=2, ensure_ascii=False)
    )

    # --- Save chart ---
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    ax = axes[0]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, k in enumerate(keys):
        label = configs[keys.index(k)][0]
        ax.plot(
            results[k]["nav"].index,
            results[k]["nav"].values,
            label=label,
            lw=1.5,
            color=colors[i],
        )
    bi = results["A"]["b"]
    ax.plot(bi.index, bi.values / bi.iloc[0], "gray", alpha=0.7, ls="--", label="HS300")
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5, label="OOS")
    ax.set_title("R10 Final v4 — NAV Comparison (6 Variants)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_ylabel("NAV")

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
            label=configs[keys.index(k)][0],
        )
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5)
    ax.set_title("Drawdown")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_ylabel("Drawdown")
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
            f"  {configs[keys.index(k)][0]}: AR={r['f']['ar']:.2%} SP={r['f']['sp']:.2f} MDD={r['f']['mdd']:.2%} Cal={r['f']['cl']:.2f} IR={r['f'].get('ir', 0):.2f}"
        )
    print(f"  Total: {time.time() - t0_all:.0f}s")
    print(f"  Report: {OUT / 'report.md'}")
