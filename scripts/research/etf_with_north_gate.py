#!/usr/bin/env python3
"""ETF rotation with 北向资金 gate — compare 3d/5d/10d gate variants vs baseline."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

START, END = "2020-01-01", "2026-06-30"
BN, VPW = 3, 0.3  # top-3, vol penalty weight
CASH_C = "511880.SH"
COMM, SLIP = 0.0005, 0.0003  # commission + ETF slippage
FREQ = "ME"
OUT = Path("data_cache/temp/reports/etf_north_gate")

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


def met(nav, bench=None):
    if len(nav) < 5:
        return {"ar": 0, "sp": 0, "mdd": 0, "cl": 0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0, "sp": 0, "mdd": 0, "cl": 0}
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
        "time_in_market": round(float((nav.diff() != 0).mean()), 4),
    }
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = r.index.intersection(br.index)
        ex = r.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(r)) - 1
        tr = r.loc[ix].std() * np.sqrt(250)
        te = ex.std() * np.sqrt(250)
        m["ir"] = round(ir, 4)
        m["ba"] = round(ba, 4)
        m["tr"] = round(tr, 4)
        m["te"] = round(te, 4) if te > 0 else 0
    yret = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    m["yr"] = yret
    return m


def build_north_gate(north_series, window):
    """Return Series of bool: True = gate open (allow trading), False = gate closed (go to cash)."""
    cum = north_series.rolling(window).sum()
    return cum >= 0


def bt(etf_c, north_gate, label, gate_name):
    t0 = time.time()
    print(f"  [{label}] ...")

    scores = cs(etf_c)
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)

    rebalance_dates = set(
        pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates)
    )
    positions = []

    for i in range(1, len(dates)):
        t, y = dates[i], dates[i - 1]

        # daily P&L
        if positions:
            dr = 0.0
            for it, w in positions:
                if t in etf_c.index and y in etf_c.index:
                    vt = etf_c.loc[t, it]
                    vy = etf_c.loc[y, it]
                    if pd.notna(vt) and pd.notna(vy) and vy > 0:
                        dr += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rebalance_dates:
            continue

        # Check gate
        gate_open = north_gate.loc[t] if t in north_gate.index else True

        if not gate_open:
            positions = [(CASH_C, 1.0)]
            nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP * 2))
            continue

        s = scores.loc[y]
        ss = s.dropna().sort_values(ascending=False)
        if len(ss) == 0:
            continue

        top = ss.head(BN).index.tolist()
        ew = 1.0 / len(top)
        positions = [(e, ew) for e in top]
        nav.iloc[i] *= max(0.80, 1 - (COMM * 2 + SLIP * 2))

        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")

    print(f"    Done [{time.time() - t0:.1f}s]")
    return {
        "f": met(nav, bench),
        "is": met(
            nav[: pd.Timestamp("2024-12-31")], bench[: pd.Timestamp("2024-12-31")]
        ),
        "oos": met(
            nav[pd.Timestamp("2025-01-01") :], bench[pd.Timestamp("2025-01-01") :]
        ),
        "nav": nav,
        "b": bench,
    }


def print_metrics(r, name):
    print(f"\n{'=' * 60}\n  {name}\n{'=' * 60}")
    for p, l in [("f", "Full"), ("is", "IS 2020-2024"), ("oos", "OOS 2025-2026")]:
        m = r[p]
        ex = f" IR={m.get('ir', 0):.2f}" if "ir" in m else ""
        print(
            f"  [{l}] AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} "
            f"Cal={m['cl']:.2f} TnM={m.get('time_in_market', 0):.1%}{ex}"
        )


def format_table_row(label, m, bench_ar=None):
    ir_str = f"{m.get('ir', 0):.2f}" if "ir" in m else "—"
    return (
        f"| {label:<20s} | {m['ar']:.2%} | {m['sp']:.2f} | "
        f"{m['mdd']:.2%} | {m['cl']:.2f} | "
        f"{m.get('time_in_market', 0):.0%} | {ir_str} |"
    )


def save_nav_comparison(results, configs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # NAV
    ax = axes[0]
    for label, _, key in configs:
        r = results[key]
        ax.plot(r["nav"].index, r["nav"].values, label=label, lw=1.5)
    b = results[configs[0][2]]["b"]
    ax.plot(b.index, b.values / b.iloc[0], "gray", alpha=0.7, ls="--", label="HS300")
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5)
    ax.set_title("ETF Rotation — NAV Comparison")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylabel("NAV")

    # Drawdown
    ax = axes[1]
    for label, _, key in configs:
        r = results[key]
        nav = r["nav"]
        dd = nav / nav.cummax() - 1
        ax.fill_between(dd.index, dd.values, 0, alpha=0.3, label=label)
    ax.set_title("Drawdown")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Date")

    fig.tight_layout()
    p = OUT / "nav_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close()
    print(f"  Chart saved: {p}")


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 60)
    print("  ETF Rotation with 北向资金 Gate")
    print("=" * 60)

    con = duckdb.connect()
    OUT.mkdir(parents=True, exist_ok=True)

    # --- Load ETF data ---
    print("\nLoading ETF data...")
    cs_ = ", ".join(repr(c) for c in EC)
    df = con.execute(
        f"SELECT etf_code AS symbol, date, close "
        f"FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) "
        f"WHERE etf_code IN ({cs_}) AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf_c = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  ETF panel: {etf_c.shape} [{time.time() - t0:.0f}s]")

    # --- Load HS300 benchmark ---
    print("Loading HS300 benchmark...")
    bdf = con.execute(
        "SELECT date, close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet',union_by_name=True) "
        "WHERE index_code='000300.SH' AND date>='2020-01-01' AND date<='2026-06-30' ORDER BY date"
    ).fetchdf()
    bench = bdf.set_index("date")["close"].sort_index()
    bench = bench.reindex(etf_c.index).ffill()
    print(f"  HS300: {len(bench)} days")

    # --- Load 北向资金 ---
    print("Loading 北向资金...")
    ndf = con.execute(
        "SELECT date, north_net_inflow FROM read_parquet('data_cache/market_data/daily/north_money/**/*.parquet',union_by_name=True) "
        "WHERE date>='2020-01-01' AND date<='2026-06-30' ORDER BY date"
    ).fetchdf()
    north = ndf.set_index("date")["north_net_inflow"].sort_index()
    north = north.reindex(etf_c.index).fillna(0)
    print(f"  北向资金: {len(north)} days")

    con.close()

    # --- Run 4 variants ---
    configs = [
        ("Baseline (no gate)", None, "baseline"),
        ("3d 北向 gate", 3, "gate_3d"),
        ("5d 北向 gate", 5, "gate_5d"),
        ("10d 北向 gate", 10, "gate_10d"),
    ]

    results = {}
    for label, window, key in configs:
        if window is None:
            gate = pd.Series(True, index=etf_c.index)
        else:
            gate = build_north_gate(north, window)
        r = bt(etf_c, gate, label, key)
        results[key] = r
        print_metrics(r, label)

    # --- Summary table ---
    print(f"\n{'=' * 60}")
    print("  FULL PERIOD COMPARISON (2020-01 ~ 2026-06)")
    print(f"{'=' * 60}")

    header = (
        f"| {'Variant':<20s} | {'AnnRet':>8s} | {'Sharpe':>6s} | "
        f"{'MaxDD':>8s} | {'Calmar':>6s} | {'TnM':>5s} | {'IR':>5s} |"
    )
    sep = (
        "|"
        + "-" * 21
        + "|"
        + "-" * 9
        + "|"
        + "-" * 7
        + "|"
        + "-" * 9
        + "|"
        + "-" * 7
        + "|"
        + "-" * 6
        + "|"
        + "-" * 6
        + "|"
    )

    lines = [header, sep]
    for label, window, key in configs:
        lines.append(format_table_row(label, results[key]["f"]))

    print("\n".join(lines))

    bench_ar = results["baseline"]["f"]["ba"]
    print(f"\n  HS300 年化: {bench_ar:.2%}")

    # --- Identify best variant ---
    best_key = max(configs, key=lambda x: results[x[2]]["f"]["sp"])
    print(f"\n  ★ Best Sharpe: {best_key[0]} ({results[best_key[2]]['f']['sp']:.2f})")

    # --- Yearly breakdown ---
    print(f"\n{'=' * 60}")
    print("  YEARLY RETURNS")
    print(f"{'=' * 60}")
    years = sorted(set().union(*[set(results[k]["f"]["yr"].keys()) for k in results]))
    yr_header = (
        f"| {'Year':<6s} | " + " | ".join(f"{k:<20s}" for _, _, k in configs) + " |"
    )
    yr_sep = "|" + "-" * 7 + "|" + "|".join("-" * 21 for _ in configs) + "|"
    print(yr_header)
    print(yr_sep)
    for y in years:
        row = (
            f"| {y:<6s} | "
            + " | ".join(
                f"{results[k]['f']['yr'].get(y, 0):>+8.2%}     " for _, _, k in configs
            )
            + " |"
        )
        print(row)

    # --- Write report ---
    print(f"\nWriting report to {OUT / 'report.md'}...")

    def rep(label, window, key):
        m = results[key]["f"]
        is_m = results[key]["is"]
        oos_m = results[key]["oos"]
        lines = f"""
### {label}

| Metric | Full | IS (2020-2024) | OOS (2025-2026) |
|--------|-----:|----------------:|-----------------:|
| Annualized Return | {m["ar"]:.2%} | {is_m["ar"]:.2%} | {oos_m["ar"]:.2%} |
| Sharpe Ratio | {m["sp"]:.2f} | {is_m["sp"]:.2f} | {oos_m["sp"]:.2f} |
| Max Drawdown | {m["mdd"]:.2%} | {is_m["mdd"]:.2%} | {oos_m["mdd"]:.2%} |
| Calmar Ratio | {m["cl"]:.2f} | {is_m["cl"]:.2f} | {oos_m["cl"]:.2f} |
| Volatility (ann.) | {m["av"]:.2%} | {is_m["av"]:.2%} | {oos_m["av"]:.2%} |
| % Months Win | {m["mw"]:.0%} | {is_m["mw"]:.0%} | {oos_m["mw"]:.0%} |
| Time in Market | {m.get("time_in_market", 0):.0%} | — | — |
| Information Ratio vs HS300 | {m.get("ir", 0):.2f} | {is_m.get("ir", 0):.2f} | {oos_m.get("ir", 0):.2f} |
"""
        # yearly
        lines += "\n**Yearly Returns:**\n\n| Year | Return |\n|------|------:|\n"
        for y in sorted(m["yr"].keys()):
            lines += f"| {y} | {m['yr'][y]:+.2%} |\n"
        return lines

    gate_summary = "\n\n| Gate Window | Cash Rule |\n|-------------|----------|\n"
    for _, w, k in configs:
        if w is None:
            gate_summary += f"| {k} | None (always in market) |\n"
        else:
            gate_summary += f"| {k} | 3d cum inflow < 0 → 511880.SH |\n"

    report = f"""# ETF Rotation with 北向资金 Gate

## Overview

Backtesting ETF momentum rotation strategy (top-{BN} of {len(EC)} ETFs, {FREQ.replace("ME", "monthly")} rebalance, equal weight) with 北向资金 cash gate.

**Period:** {START} → {END}

**Methodology:**
- Score = (exp(slope×250)-1) × R² of log-price regression over 20d window (50% weight) + vol rank (50% weight, VPW={VPW})
- Top-{BN} ETFs selected each rebalance date
- Gate: cumulative north net inflow over N days < 0 → all to 511880.SH (money market ETF)
- Costs: {COMM:.1%} commission + {SLIP:.1%} slippage per side

{gate_summary}

## 4 Variant Comparison

| Variant | AnnRet | Sharpe | MaxDD | Calmar | TnM | IR vs HS300 |
|---------|------:|------:|------:|------:|---:|:---------:|"""

    for label, window, key in configs:
        m = results[key]["f"]
        report += f"\n| {label} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | {m['cl']:.2f} | {m.get('time_in_market', 0):.0%} | {m.get('ir', 0):.2f} |"

    report += "\n\n## Detailed Results\n"

    for label, window, key in configs:
        report += rep(label, window, key)

    report += "\n## Conclusion\n\n"
    best = max(configs, key=lambda x: results[x[2]]["f"]["sp"])
    best_ar = results[best[2]]["f"]["ar"]
    best_sp = results[best[2]]["f"]["sp"]
    base_ar = results["baseline"]["f"]["ar"]
    base_sp = results["baseline"]["f"]["sp"]

    report += (
        f"- **Best variant**: {best[0]} (Sharpe {best_sp:.2f}, AR {best_ar:.2%})\n"
    )
    report += f"- Baseline (no gate): Sharpe {base_sp:.2f}, AR {base_ar:.2%}\n"
    report += f"- HS300 benchmark: {results['baseline']['f']['ba']:.2%} annualized\n\n"

    # Gate effect analysis
    gates = [(w, key) for _, w, key in configs if w is not None]
    if gates:
        best_gate_key = max(gates, key=lambda x: results[x[1]]["f"]["sp"])
        report += f"- **Optimal gate window**: {best_gate_key[0]}d\n"
        for w, k in gates:
            m = results[k]["f"]
            tm = m.get("time_in_market", 0)
            report += f"  - {w}d gate: Sharpe {m['sp']:.2f}, Time in market {tm:.0%}\n"

    report += f"\n\n---\n*Generated by `scripts/research/etf_with_north_gate.py` at {pd.Timestamp.now():%Y-%m-%d %H:%M}*"

    (OUT / "report.md").write_text(report)

    # --- Save chart ---
    save_nav_comparison(results, configs)

    # --- Also save gate time series ---
    gate_df = pd.DataFrame({"north_3d_sum": north.rolling(3).sum()})
    gate_df["3d_gate"] = gate_df["north_3d_sum"] >= 0
    gate_df["north_5d_sum"] = north.rolling(5).sum()
    gate_df["5d_gate"] = gate_df["north_5d_sum"] >= 0
    gate_df["north_10d_sum"] = north.rolling(10).sum()
    gate_df["10d_gate"] = gate_df["north_10d_sum"] >= 0
    gate_df = gate_df.loc["2020-01-01":]
    gate_stats = pd.DataFrame(
        {
            "gate": ["3d", "5d", "10d"],
            "closed_pct": [
                round((~gate_df["3d_gate"]).mean(), 4),
                round((~gate_df["5d_gate"]).mean(), 4),
                round((~gate_df["10d_gate"]).mean(), 4),
            ],
        }
    )
    (OUT / "gate_stats.json").write_text(gate_stats.to_json(orient="records", indent=2))

    # --- Print final summary ---
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    for label, window, key in configs:
        m = results[key]["f"]
        print(
            f"  {label:<20s}: AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} "
            f"Cal={m['cl']:.2f} TnM={m.get('time_in_market', 0):.0%} IR={m.get('ir', 0):.2f}"
        )
    print(f"\n  ★ Best Sharpe: {best[0]} ({best_sp:.2f})")
    print(f"  HS300 bench: AR={bench_ar:.2%}")
    print(f"\n  Total time: {time.time() - t0:.0f}s")
    print(f"  Output: {OUT / 'report.md'}")
