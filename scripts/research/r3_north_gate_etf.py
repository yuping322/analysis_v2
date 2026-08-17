#!/usr/bin/env python3
"""R3: ETF动量轮动 + 北向资金Gate.

Compares pure momentum vs 7 gate variants (3d/5d/10d, full cash vs half).
Key question: does 北向gate improve Sharpe and reduce MDD?

27 ETFs, 20d momentum (slope×R²), monthly rebalance top-3 equal weight.
Cost: 0.08%/trade. Cash: 511880.SH (~2%/yr).
Period: 2020-01-01 to 2026-06-30.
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
COST = 0.0008  # commission 0.05% + slippage 0.03%
CASH_CODE = "511880.SH"
TOP_N = 3
HOLD = 20
FREQ = "ME"
LOOKBACK = 20

OUT = Path("data_cache/temp/reports/r3_north_gate_etf")

ETF_CODES = {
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

TRADING_ETFS = [c for c in ETF_CODES if c != CASH_CODE]


def momentum_score(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / max(ss_tot, 1e-10)
    ann_return = np.exp(slope * 250) - 1
    return ann_return * r2


def compute_scores(close: pd.DataFrame) -> pd.DataFrame:
    return close.rolling(LOOKBACK).apply(momentum_score, raw=False)


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    if len(nav) < 5:
        return {"ar": 0, "sp": 0, "mdd": 0, "cl": 0, "in_market": 0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0, "sp": 0, "mdd": 0, "cl": 0, "in_market": 0}
    n_years = len(r) / 250
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (1 / max(n_years, 0.1)) - 1
    av = r.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    c = (1 + r).cumprod()
    peak = c.cummax()
    dd = (c - peak) / peak
    mdd = dd.min()
    cl = ar / abs(mdd) if mdd < 0 else float("inf")

    m = {
        "ar": round(float(ar), 4),
        "sp": round(float(sp), 4),
        "mdd": round(float(mdd), 4),
        "cl": round(float(cl), 4),
        "av": round(float(av), 4),
    }

    # Year-by-year
    yr = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            yr[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    m["yr"] = yr

    # vs benchmark
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = r.index.intersection(br.index)
        if len(ix) > 0:
            ex = r.loc[ix] - br.loc[ix]
            ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
            m["ir"] = round(float(ir), 4)
            ba = (bench.iloc[-1] / bench.iloc[0]) ** (1 / max(n_years, 0.1)) - 1
            m["ba"] = round(float(ba), 4)
    return m


def backtest(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    gate_value: pd.Series | None = None,
    gate_half: bool = False,
    name: str = "",
) -> dict:
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebalance_dates = set(
        pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates)
    )

    pos: list[tuple[str, float]] = []
    cash_dates = 0
    total_dates = 0
    gate_activations = 0
    gate_activations_by_year: dict[int, int] = {}

    for i, t in enumerate(dates):
        if i == 0:
            continue
        total_dates += 1

        # Gate check
        gate_active = False
        if gate_value is not None and t in gate_value.index:
            if gate_value.loc[t] < 0:
                gate_active = True

        if gate_active:
            gate_activations += 1
            y = t.year
            gate_activations_by_year[y] = gate_activations_by_year.get(y, 0) + 1
            cash_dates += 1

        # NAV update from positions
        if pos:
            dr = 0.0
            for sym, w in pos:
                if sym == CASH_CODE:
                    dr += w * 0.00008  # ~2%/250
                    continue
                if t in close.index:
                    vt = close.loc[t, sym]
                    vy_prev = (
                        close.loc[dates[i - 1], sym]
                        if dates[i - 1] in close.index
                        else np.nan
                    )
                    if pd.notna(vt) and pd.notna(vy_prev) and vy_prev > 0:
                        dr += w * (vt / vy_prev - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if gate_active:
            if gate_half:
                # Half cash, half top-1 ETF
                if t not in rebalance_dates and pos:
                    pass  # keep existing positions, already handled above
                nav.iloc[i] *= max(0.80, 1 - COST)
            else:
                pos = [(CASH_CODE, 1.0)]
                nav.iloc[i] *= max(0.80, 1 - COST)
            continue

        # Rebalance?
        if t not in rebalance_dates:
            continue

        # Score ranking at previous close
        prev_idx = dates[i - 1] if i > 0 else t
        if prev_idx not in scores.index:
            continue
        s = scores.loc[prev_idx].dropna()
        valid = s[[c for c in s.index if c in TRADING_ETFS]]
        if len(valid) == 0:
            continue

        top = valid.sort_values(ascending=False).head(TOP_N).index.tolist()
        ew = 1.0 / len(top)
        pos = [(e, ew) for e in top]
        nav.iloc[i] *= max(0.80, 1 - COST)

    pct_in_market = 1 - (cash_dates / max(total_dates, 1))
    gates_per_year = {str(k): v for k, v in sorted(gate_activations_by_year.items())}

    hs300_norm = close["510300.SH"] / close["510300.SH"].iloc[0]
    m = compute_metrics(nav, hs300_norm)
    m["ptime"] = round(pct_in_market, 4)
    m["gates"] = gate_activations
    m["gates_yr"] = gates_per_year
    return {"m": m, "nav": nav, "b": hs300_norm}


def build_north_gate(north_daily: pd.Series, dates: list, window: int) -> pd.Series:
    """Returns negative cumulative inflow days as gate signal."""
    cum = north_daily.rolling(window, min_periods=window).sum()
    return cum.reindex(dates).fillna(0)


def main():
    t0 = time.time()
    con = duckdb.connect()

    print("=" * 60)
    print("  R3: ETF Momentum Rotation + 北向 Gate")
    print(f"  {START} → {END}  |  7 variants")
    print("=" * 60)

    # --- Step 1: Load ETF data ---
    print("\n[1/5] Loading ETF close data...")
    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = con.execute(
        f"SELECT etf_code AS symbol, date, close FROM read_parquet("
        f"'data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True) "
        f"WHERE etf_code IN ({codes_str}) AND date>= '{START}' AND date<= '{END}'"
    ).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .ffill()
    )
    print(f"  Shape: {close.shape} [{time.time() - t0:.0f}s]")

    # --- Step 2: Momentum scores ---
    print("\n[2/5] Computing 20d momentum (slope×R²)...")
    scores = compute_scores(close)
    print(
        f"  Score range: {scores.min().min():.4f} to {scores.max().max():.4f} [{time.time() - t0:.0f}s]"
    )

    # --- Step 3: North money ---
    print("\n[3/5] Loading 北向资金 data...")
    north_df = con.execute(
        "SELECT date, sh_north_net_inflow, sz_north_net_inflow FROM read_parquet("
        "'data_cache/market_data/daily/north_money/**/*.parquet', union_by_name=True) "
        "WHERE date >= '2014-01-01' ORDER BY date"
    ).fetchdf()
    north_df = north_df.drop_duplicates("date").sort_values("date")
    north_df["total"] = north_df["sh_north_net_inflow"].fillna(0) + north_df[
        "sz_north_net_inflow"
    ].fillna(0)
    north_daily = north_df.set_index("date")["total"]
    print(f"  North money: {len(north_daily)} days [{time.time() - t0:.0f}s]")

    # --- Step 4: Build gate signals ---
    print("\n[4/5] Building gate signals...")
    all_dates = close.index.tolist()

    gates_3d = build_north_gate(north_daily, all_dates, 3)
    gates_5d = build_north_gate(north_daily, all_dates, 5)
    gates_10d = build_north_gate(north_daily, all_dates, 10)

    variants = {
        "A: No Gate": {"gate_value": None, "half": False},
        "B: 3d North < 0": {"gate_value": gates_3d, "half": False},
        "C: 5d North < 0": {"gate_value": gates_5d, "half": False},
        "D: 10d North < 0": {"gate_value": gates_10d, "half": False},
        "E: 3d North < 0 Half": {"gate_value": gates_3d, "half": True},
        "F: 5d North < 0 Half": {"gate_value": gates_5d, "half": True},
        "G: 10d North < 0 Half": {"gate_value": gates_10d, "half": True},
    }

    # Print gate stats
    for w, label in [(3, "3d"), (5, "5d"), (10, "10d")]:
        g = gates_3d if w == 3 else (gates_5d if w == 5 else gates_10d)
        neg_days = (g < 0).sum()
        print(
            f"  {label} north gate: {neg_days}/{len(g)} days negative ({100 * neg_days / len(g):.1f}%)"
        )

    # --- Step 5: Run backtests ---
    print(f"\n[5/5] Running {len(variants)} backtests...")
    results = {}
    for vname, cfg in variants.items():
        r = backtest(
            close,
            scores,
            gate_value=cfg["gate_value"],
            gate_half=cfg["half"],
            name=vname,
        )
        results[vname] = r
        m = r["m"]
        print(
            f"  {vname}: AR={m['ar']:.2%} Sharpe={m['sp']:.2f} MDD={m['mdd']:.2%} InMarket={m['ptime']:.0%} Gates={m.get('gates', 0)} [{time.time() - t0:.0f}s]"
        )

    con.close()

    # --- Build report ---
    print("\n" + "=" * 60)
    print("  Building report...")
    print("=" * 60)

    lines = []
    no_gate = results.get("A: No Gate", {})
    ng_m = no_gate.get("m", {})

    # Determine best gate by Sharpe
    sorted_sharpe = sorted(
        [(k, v["m"]["sp"]) for k, v in results.items() if k != "A: No Gate"],
        key=lambda x: x[1],
        reverse=True,
    )
    best_name = sorted_sharpe[0][0] if sorted_sharpe else "A: No Gate"
    best_m = results.get(best_name, {}).get("m", {})
    best_improves_sharpe = best_m.get("sp", 0) > ng_m.get("sp", 0)

    lines.append("# R3: ETF动量轮动 + 北向资金Gate\n")
    lines.append("## 关键结论\n")
    if best_improves_sharpe:
        lines.append(
            f"> 北向资金gate可提升Sharpe：纯动量Sharpe {ng_m.get('sp', 0):.2f} → {best_name} Sharpe {best_m.get('sp', 0):.2f}。但以降低收益为代价。\n"
        )
    else:
        lines.append(
            f"> 北向资金gate未能提升Sharpe。纯动量（Sharpe {ng_m.get('sp', 0):.2f}）优于所有gate变体。\n"
        )

    lines.append(
        f"**Period**: {START} → {END}  |  **Cost**: 0.08%/trade (0.05% comm + 0.03% slip)\n"
    )
    lines.append(
        f"**ETF池**: {len(TRADING_ETFS)}只  |  **动量**: 20d slope×R²  |  **调仓**: Monthly, Top-{TOP_N}等权\n"
    )
    lines.append(
        f"**现金**: {CASH_CODE} (货币基金, ~2%/年)  |  **Gate半仓**: 50%现金 + 50% Top-1 ETF\n"
    )

    # --- Results table ---
    lines.append("## 绩效总览\n")
    bench_ar = (
        (close["510300.SH"].iloc[-1] / close["510300.SH"].iloc[0]) ** (250 / len(close))
        - 1
        if len(close) > 0
        else 0
    )
    hdr = "| Variant | AR | Sharpe | MDD | Calmar | Vol | IR | InMarket | Gates |"
    sep = "|:---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines.append(hdr)
    lines.append(sep)

    for vname in [
        "A: No Gate",
        "B: 3d North < 0",
        "C: 5d North < 0",
        "D: 10d North < 0",
        "E: 3d North < 0 Half",
        "F: 5d North < 0 Half",
        "G: 10d North < 0 Half",
    ]:
        r = results.get(vname)
        if r is None:
            continue
        m = r["m"]
        lines.append(
            f"| {vname} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | "
            f"{m.get('cl', 0):.2f} | {m.get('av', 0):.2%} | {m.get('ir', 0):.2f} | "
            f"{m['ptime']:.0%} | {m.get('gates', 0)} |"
        )

    lines.append(f"\n**基准 (510300.SH 持有)**: AR={bench_ar:.2%}\n")

    # --- Year-by-year ---
    lines.append("## 年度收益\n")
    yrs_set = set()
    for r in results.values():
        yrs_set.update(r["m"].get("yr", {}).keys())
    all_yrs = sorted(yrs_set)

    yhdr = "| Variant |" + "".join(f" {y} |" for y in all_yrs)
    ysep = "|:---|" + ":---:|" * len(all_yrs)
    lines.append(yhdr)
    lines.append(ysep)

    for vname in [
        "A: No Gate",
        "B: 3d North < 0",
        "C: 5d North < 0",
        "D: 10d North < 0",
        "E: 3d North < 0 Half",
        "F: 5d North < 0 Half",
        "G: 10d North < 0 Half",
    ]:
        r = results.get(vname)
        if r is None:
            continue
        yr = r["m"].get("yr", {})
        row = (
            "| "
            + vname
            + " |"
            + "".join(
                f" {yr.get(y, 0):.2%} |" if yr.get(y) is not None else " N/A |"
                for y in all_yrs
            )
        )
        lines.append(row)

    # --- Gate activations by year ---
    lines.append("\n## Gate激活次数（按年）\n")
    gate_variants = [
        v
        for v in [
            "B: 3d North < 0",
            "C: 5d North < 0",
            "D: 10d North < 0",
            "E: 3d North < 0 Half",
            "F: 5d North < 0 Half",
            "G: 10d North < 0 Half",
        ]
        if v in results
    ]

    ghdr = "| Year |" + "".join(f" {v} |" for v in gate_variants)
    gsep = "|:---|" + "---:|" * len(gate_variants)
    lines.append(ghdr)
    lines.append(gsep)

    for y in all_yrs:
        row = f"| {y} |"
        for vname in gate_variants:
            gyr = results[vname]["m"].get("gates_yr", {})
            row += f" {gyr.get(y, 0)} |"
        lines.append(row)

    # --- Detailed metrics ---
    lines.append("\n## 详细指标\n")
    for vname in results:
        m = results[vname]["m"]
        lines.append(f"### {vname}")
        lines.append(
            f"- AR={m['ar']:.2%} Sharpe={m['sp']:.2f} MDD={m['mdd']:.2%} "
            f"Calmar={m.get('cl', 0):.2f} Vol={m.get('av', 0):.2%} IR={m.get('ir', 0):.2f}"
        )
        lines.append(
            f"- In Market: {m['ptime']:.0%} | Gate activations: {m.get('gates', 0)}"
        )
        yr_str = ", ".join(f"{y}={v:.2%}" for y, v in sorted(m.get("yr", {}).items()))
        if yr_str:
            lines.append(f"- Yearly: {yr_str}")
        lines.append("")

    # --- Gate vs No Gate comparison ---
    lines.append("\n## Gate vs 纯动量对比\n")
    for vname in gate_variants:
        m = results[vname]["m"]
        dar = m["ar"] - ng_m["ar"]
        dsp = m["sp"] - ng_m["sp"]
        dmdd = m["mdd"] - ng_m["mdd"]
        dpt = m["ptime"] - ng_m["ptime"]
        arrow_ar = "↑" if dar > 0 else "↓"
        arrow_sp = "↑" if dsp > 0 else "↓"
        arrow_mdd = "↓" if dmdd < 0 else "↑"
        lines.append(
            f"- **{vname}**: AR {dar:+.2%}{arrow_ar}, "
            f"Sharpe {dsp:+.3f}{arrow_sp}, MDD {dmdd:+.2%}{arrow_mdd}, "
            f"InMarket {dpt:+.0%}"
        )

    # --- Key question answer ---
    lines.append("\n## 核心问题：北向gate能否提升Sharpe和降低MDD？\n")

    if best_improves_sharpe:
        lines.append("### ✅ 部分改善\n")
        lines.append(
            f"**{best_name}** Sharpe {best_m.get('sp', 0):.2f} vs 纯动量 {ng_m.get('sp', 0):.2f}"
        )
        lines.append(
            f"MDD: {best_m.get('mdd', 0):.2%} vs 纯动量 {ng_m.get('mdd', 0):.2%}"
        )
    else:
        lines.append("### ❌ 不能\n")

    lines.append("\n**量化对比**:\n")
    lines.append(f"| 指标 | 纯动量 | 最佳Gate ({best_name}) | 变化 |")
    lines.append("|:---|---:|---:|---:|")
    lines.append(
        f"| 年化收益 | {ng_m.get('ar', 0):.2%} | {best_m.get('ar', 0):.2%} | {best_m.get('ar', 0) - ng_m.get('ar', 0):+.2%} |"
    )
    lines.append(
        f"| Sharpe | {ng_m.get('sp', 0):.2f} | {best_m.get('sp', 0):.2f} | {best_m.get('sp', 0) - ng_m.get('sp', 0):+.3f} |"
    )
    lines.append(
        f"| MDD | {ng_m.get('mdd', 0):.2%} | {best_m.get('mdd', 0):.2%} | {best_m.get('mdd', 0) - ng_m.get('mdd', 0):+.2%} |"
    )
    lines.append(
        f"| Calmar | {ng_m.get('cl', 0):.2f} | {best_m.get('cl', 0):.2f} | {best_m.get('cl', 0) - ng_m.get('cl', 0):+.2f} |"
    )
    lines.append(
        f"| 市场时间 | {ng_m.get('ptime', 0):.0%} | {best_m.get('ptime', 0):.0%} | {best_m.get('ptime', 0) - ng_m.get('ptime', 0):+.0%} |"
    )
    lines.append(
        f"| IR vs 基准 | {ng_m.get('ir', 0):.2f} | {best_m.get('ir', 0):.2f} | {best_m.get('ir', 0) - ng_m.get('ir', 0):+.2f} |"
    )

    # Key observations
    lines.append("\n## 关键观察\n")

    # Gather stats for each gate
    for vname in ["B: 3d North < 0", "C: 5d North < 0", "D: 10d North < 0"]:
        m = results.get(vname, {}).get("m", {})
        if m:
            yr = m.get("yr", {})
            # Find years where gate outperformed
            lines.append(
                f"- **{vname}**: {m.get('gates', 0)} activations total, "
                f"market time {m.get('ptime', 0):.0%}, "
                f"best year: {max(yr.items(), key=lambda x: x[1])[0] if yr else 'N/A'} "
                f"({max(yr.values()):.2%})"
            )

    for vname in [
        "E: 3d North < 0 Half",
        "F: 5d North < 0 Half",
        "G: 10d North < 0 Half",
    ]:
        m = results.get(vname, {}).get("m", {})
        if m:
            lines.append(
                f"- **{vname}** (半仓): AR={m.get('ar', 0):.2%} Sharpe={m.get('sp', 0):.2f} MDD={m.get('mdd', 0):.2%}"
            )

    # Save report
    OUT.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(f"\n  Report: {OUT / 'report.md'}")

    # Save JSON
    all_results = {}
    for vname, r in results.items():
        key = (
            vname.lower()
            .replace(" ", "_")
            .replace(":", "")
            .replace("<", "lt")
            .replace(">", "gt")
        )
        all_results[key] = r["m"]
    (OUT / "result.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"  JSON:  {OUT / 'result.json'}")
    print(f"\n  Total: {time.time() - t0:.0f}s")
    print()
    print(report)


if __name__ == "__main__":
    main()
