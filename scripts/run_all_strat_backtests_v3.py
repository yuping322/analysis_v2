#!/usr/bin/env python3
"""Unified backtest for all 10 migration strategies.
Writes report to data_cache/temp/backtest/strat_comparison_all/report.md
"""

import json
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

pd.set_option("display.width", 160)

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.core import FactorCache

START, END = "2018-01-01", "2025-12-31"
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...", flush=True)
cache = FactorCache()
ohlcv = cache.load_market_panel(START, END)
close = ohlcv["close"]
print(f"  stock close: {close.shape}", flush=True)

# ETF hist
import pyarrow.parquet as pq


def load_parquet_panel(base, cols, code_col="code", val_col="close"):
    recs = []
    for p in sorted(base.glob("date=*/*.parquet")):
        try:
            t = pq.read_table(p, columns=cols).to_pandas()
        except:
            pf = pq.ParquetFile(p)
            t = pf.read(columns=cols).to_pandas()
        d = p.parent.name.split("=")[1]
        t["date"] = pd.to_datetime(d)
        recs.append(t)
    if not recs:
        return pd.DataFrame()
    df = pd.concat(recs, ignore_index=True)
    df = df[(df["date"] >= START) & (df["date"] <= END)]
    return df.pivot_table(index="date", columns=code_col, values=val_col)


etf_close = load_parquet_panel(
    Path("data_cache/market_data/daily/etf_hist"),
    ["etf_code", "close", "amount"],
    "etf_code",
)
print(f"  etf close: {etf_close.shape}", flush=True)
idx_close = load_parquet_panel(
    Path("data_cache/market_data/daily/index_daily"), ["code", "close"], "code"
)
print(f"  index close: {idx_close.shape}", flush=True)
nav_panel = load_parquet_panel(
    Path("data_cache/market_data/daily/fund_nav"),
    ["code", "unit_nav"],
    "code",
    "unit_nav",
)
print(f"  fund nav: {nav_panel.shape}", flush=True)
val_raw = load_parquet_panel(
    Path("data_cache/market_data/daily/stock_valuation"),
    ["symbol", "pe_ratio", "pb_ratio", "market_cap", "circulating_market_cap"],
    "symbol",
    "pe_ratio",
)
if not val_raw.empty:
    val_dfs = {}
    for col in ["pe_ratio", "pb_ratio", "market_cap", "circulating_market_cap"]:
        val_dfs[col] = load_parquet_panel(
            Path("data_cache/market_data/daily/stock_valuation"),
            ["symbol", col],
            "symbol",
            col,
        )
    print(f"  val panels: { {k: v.shape for k, v in val_dfs.items()} }", flush=True)
else:
    val_dfs = {}


def bt(close_panel, factor, top_k=30, rebalance="weekly", min_names=5):
    cfg = FactorStrategyConfig(
        top_k=top_k,
        rebalance=rebalance,
        direction="long",
        min_names=min_names,
        enforce_t_plus_1=False,
    )
    try:
        r = run_factor_strategy_backtest(close_panel, factor, config=cfg)
        return {
            "ann": r.result.annual_return or 0,
            "sharpe": r.result.sharpe_ratio or 0,
            "dd": r.result.max_drawdown or 0,
            "tot": r.result.total_return or 0,
        }
    except Exception as e:
        return {"error": str(e)}


# Baseline
print("Baseline...", flush=True)
bl = bt(close, pd.DataFrame(1.0, index=close.index, columns=close.columns), top_k=9999)
print(
    f"  EW: ann={bl['ann']:+.2%} sharpe={bl['sharpe']:.2f} dd={bl['dd']:.2%}",
    flush=True,
)
results = {"BL_Market_EW": bl}

# ── S1 ETF折溢价 ──
print("S1 ETF折溢价...", flush=True)
try:
    code_map = {}
    for ec in etf_close.columns:
        p = ec[:6]
        for nc in nav_panel.columns:
            if nc.startswith(p):
                code_map[ec], found = nc, True
                break
    if code_map:
        ckeys = list(code_map.keys())
        cd = etf_close.index.intersection(nav_panel.index)
        prem = pd.DataFrame(0.0, index=cd, columns=ckeys)
        for ec, nc in code_map.items():
            if ec in etf_close and nc in nav_panel:
                prem[ec] = (
                    etf_close.loc[cd, ec].values / nav_panel.loc[cd, nc].values - 1
                )
        results["S1_ETF_Premium"] = bt(
            etf_close.loc[cd, ckeys], -prem, top_k=3, min_names=1
        )
    else:
        results["S1_ETF_Premium"] = {"error": "code mismatch"}
except Exception as e:
    results["S1_ETF_Premium"] = {"error": str(e)}
print(f"  {results['S1_ETF_Premium']}", flush=True)

# ── S2 ETF动量 ──
print("S2 ETF动量...", flush=True)
try:
    f = etf_close.copy() * np.nan
    for c in etf_close.columns:
        s = etf_close[c].dropna()
        if len(s) < 34:
            continue
        y = np.log(s.values)
        x = np.arange(len(y))
        sl = np.polyfit(x, y, 1)[0]
        ar = math.expm1(sl * 250)
        p = sl * x + np.polyfit(x, y, 1)[1]
        ssr = np.sum((y - p) ** 2)
        sst = np.sum((y - np.mean(y)) ** 2) or 1e-10
        r2 = 1 - ssr / sst
        f.loc[s.index, c] = ar * r2
    f = f.rank(axis=1, pct=True).fillna(0)
    results["S2_ETF_Momentum"] = bt(
        etf_close, f, top_k=3, rebalance="monthly", min_names=1
    )
except Exception as e:
    results["S2_ETF_Momentum"] = {"error": str(e)}
print(f"  {results['S2_ETF_Momentum']}", flush=True)

# ── S3 指数动量 ──
print("S3 指数动量...", flush=True)
try:
    targets = [
        c for c in ["000300.SH", "000905.SH", "399006.SZ"] if c in idx_close.columns
    ]
    c3 = idx_close[targets]
    f3 = c3.pct_change(29).rank(axis=1, pct=True).fillna(0)
    results["S3_Index_Momentum"] = bt(c3, f3, top_k=1, rebalance="weekly", min_names=1)
except Exception as e:
    results["S3_Index_Momentum"] = {"error": str(e)}
print(f"  {results['S3_Index_Momentum']}", flush=True)


# ── S4-S10: 用估值面板 ──
def _per_date_factor(close_panel, val_dicts, screener):
    """Build factor panel by applying screener per date."""
    common_idx = close_panel.index
    for v in val_dicts.values():
        if not v.empty:
            common_idx = common_idx.intersection(v.index)
    f = close_panel.loc[common_idx].copy() * np.nan
    for dt in common_idx:
        kwargs = {
            k: v.loc[dt] if not v.empty else pd.Series(dtype=float)
            for k, v in val_dicts.items()
        }
        sel = screener(**kwargs)
        if sel is not None and len(sel) > 0:
            valid = [s for s in sel if s in close_panel.columns and s in f.columns]
            if valid:
                f.loc[dt, valid] = 1.0
    return f.fillna(0)


def screen_s4(pe_ratio, pb_ratio, **kw):
    """Proxy F-Score: 1/pe - pb → quality"""
    p = pe_ratio.dropna()
    b = pb_ratio.dropna()
    both = p.index.intersection(b.index)
    if len(both) < 30:
        return None
    qual = (1 / p[both].clip(lower=0.01)) - b[both]
    return qual.nlargest(30).index.tolist()


def screen_s5(market_cap, **kw):
    c = market_cap.dropna()
    if len(c) < 100:
        return None
    return c.nsmallest(max(5, int(len(c) * 0.05))).index.tolist()


def screen_s6(pe_ratio, pb_ratio, market_cap, **kw):
    p = pe_ratio.dropna()
    b = pb_ratio.dropna()
    c = market_cap.dropna()
    both = p.index.intersection(b.index).intersection(c.index)
    if len(both) < 100:
        return None
    r1 = both[
        p[both] > p[both].median()
    ]  # high earnings → low PE → pick above median PE? No, pick high earnings/低PE
    r1 = both[p[both] < p[both].median()]  # correct: low PE = high earnings
    r2 = r1[b[r1] < b[r1].median()]
    n = max(5, int(len(r2) * 0.1))
    r3 = c[r2].nsmallest(n).index if len(r2) > n else r2
    return r3.tolist()


def screen_s7(pe_ratio, pb_ratio, market_cap, **kw):
    p = pe_ratio.dropna()
    b = pb_ratio.dropna()
    c = market_cap.dropna()
    both = p.index.intersection(b.index).intersection(c.index)
    if len(both) < 100:
        return None
    growth = both[p[both] < p[both].quantile(0.3)]  # low PE = high growth
    peg = growth[b[growth] < b[growth].median()]
    small = c[peg].nsmallest(max(4, min(10, len(peg)))).index
    return small.tolist()


def screen_s8(pe_ratio, pb_ratio, market_cap, **kw):
    p = pe_ratio.dropna()
    b = pb_ratio.dropna()
    c = market_cap.dropna()
    both = p.index.intersection(b.index).intersection(c.index)
    if len(both) < 50:
        return None
    large = c.nlargest(max(50, int(len(c) * 0.2))).index.intersection(both)
    if len(large) < 5:
        return None
    pass1 = large[(p[large] > 0) & (p[large] < 20) & (b[large] < 20)]
    if len(pass1) < 3:
        return None
    score = (1 / p[pass1]) * 100 - b[pass1]
    return score.nlargest(min(100, len(score))).index.tolist()


def screen_s9(pe_ratio, pb_ratio, market_cap, **kw):
    p = pe_ratio.dropna()
    b = pb_ratio.dropna()
    c = market_cap.dropna()
    both = p.index.intersection(b.index).intersection(c.index)
    if len(both) < 100:
        return None
    hi = both[(p[both] > 0) & (p[both] < 30)]
    if len(hi) < 5:
        return None
    peg = p[hi] ** 2 / 100
    ok = hi[peg <= 1.0]
    if len(ok) < 3:
        return None
    small = c[ok].nsmallest(min(10, len(ok))).index
    return small.tolist()


def screen_s10(pe_ratio, pb_ratio, **kw):
    p = pe_ratio.dropna()
    b = pb_ratio.dropna()
    both = p.index.intersection(b.index)
    if len(both) < 200:
        return None
    r1 = both[p[both] < 25]
    if len(r1) < 100:
        return None
    r2 = b[r1].nsmallest(100).index
    r3 = p[r2].nsmallest(50).index
    return r3.tolist()


screens = [
    ("S4_FScore_RSRS", val_dfs, screen_s4, 30, "monthly"),
    ("S5_MicroCap", val_dfs, screen_s5, 10, "weekly"),
    ("S6_MultiFactor", val_dfs, screen_s6, 10, "weekly"),
    ("S7_PEG_Growth", val_dfs, screen_s7, 4, "weekly"),
    ("S8_PB_POE_MA", val_dfs, screen_s8, 5, "monthly"),
    ("S9_HighGrowth_PEG", val_dfs, screen_s9, 10, "weekly"),
    ("S10_ThreeRound", val_dfs, screen_s10, 50, "weekly"),
]

for name, vd, scr, tk, rb in screens:
    print(f"{name}...", flush=True)
    try:
        fp = _per_date_factor(close, vd, scr)
        results[name] = bt(close.loc[fp.index], fp, top_k=tk, rebalance=rb)
    except Exception as e:
        results[name] = {"error": str(e)}
    print(f"  {results[name]}", flush=True)

# ── Summary ──
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
rows = []
for name, r in results.items():
    if "error" in r:
        rows.append(
            {
                "Strategy": name,
                "AnnRet": "ERR",
                "Sharpe": "ERR",
                "MaxDD": "ERR",
                "TotRet": "ERR",
            }
        )
    else:
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r['ann']:+.2%}",
                "Sharpe": f"{r['sharpe']:.2f}",
                "MaxDD": f"{r['dd']:.2%}",
                "TotRet": f"{r['tot']:+.2%}",
            }
        )
df = pd.DataFrame(rows)
print(df.to_string(index=False))

with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
with open(OUT / "report.md", "w") as f:
    f.write("# 10策略回测结果\n\n")
    f.write(
        f"区间: {START}~{END}\n\n| 策略 | 年化 | 夏普 | 最大回撤 | 总收益 |\n|---|---:|---:|---:|---:|\n"
    )
    for name, r in results.items():
        if "error" in r:
            f.write(f"| {name} | ❌ {r['error']} | — | — | — |\n")
        else:
            f.write(
                f"| {name} | {r['ann']:+.2%} | {r['sharpe']:.2f} | {r['dd']:.2%} | {r['tot']:+.2%} |\n"
            )
print(f"\nReport: {OUT / 'report.md'}")
