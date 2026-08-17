#!/usr/bin/env python3
"""Run all 10 strategy backtests with REAL financial factors.

Fixes:
- S4: uses consolidated f_score + financial signals (not PE/PB proxy)
- S5/S6/S9: no longer identical — different factor chains
- S7: uses yoy_eps + growth
- S9: uses yoy_np_q + yoy_or_q
- S10: uses consolidated growth factor
- fund_nav still short (only 2026) → S1 skipped
"""

import json
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
# Import consolidated reader
import sys

import numpy as np
import pandas as pd

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.core import FactorCache

sys.path.insert(0, str(Path.cwd()))
from scripts.backfill_factor_cache import get_consolidated_factor

START, END = "2020-01-02", "2025-12-31"
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)

print("Load data...", flush=True)
cache = FactorCache()
close = cache.load_market_panel(START, END)["close"]
print(f"  A-share close: {close.shape}")

# Stock valuation panels
import pyarrow.parquet as pq


def load_val_panel(key):
    rows = []
    base = Path("data_cache/market_data/daily/stock_valuation")
    for p in sorted(base.glob("date=*/*.parquet")):
        d = p.parent.name.split("=")[1][:10]
        if d < START[:10] or d > END[:10]:
            continue
        try:
            t = pq.ParquetFile(p).read(columns=["symbol", key]).to_pandas()
        except:
            t = pq.read_table(p, columns=["symbol", key]).to_pandas()
        t["_date"] = pd.Timestamp(d)
        rows.append(t)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df.pivot_table(index="_date", columns="symbol", values=key)


pe_p = load_val_panel("pe_ratio")
pb_p = load_val_panel("pb_ratio")
mc_p = load_val_panel("market_cap")
cmc_p = load_val_panel("circulating_market_cap")
print("  val panels ready")

# ETF close
etf_rows = []
base = Path("data_cache/market_data/daily/etf_hist")
for p in sorted(base.glob("date=*/*.parquet")):
    d = p.parent.name.split("=")[1][:10]
    if d < START[:10] or d > END[:10]:
        continue
    try:
        t = pq.ParquetFile(p).read(columns=["etf_code", "close"]).to_pandas()
    except:
        t = pq.read_table(p, columns=["etf_code", "close"]).to_pandas()
    t["_date"] = pd.Timestamp(d)
    etf_rows.append(t)
etf_close = (
    pd.concat(etf_rows, ignore_index=True).pivot_table(
        index="_date", columns="etf_code", values="close"
    )
    if etf_rows
    else pd.DataFrame()
)
print(f"  ETF close: {etf_close.shape}")

# Index close
idx_rows = []
base = Path("data_cache/market_data/daily/index_daily")
for p in sorted(base.glob("date=*/*.parquet")):
    d = p.parent.name.split("=")[1][:10]
    if d < START[:10] or d > END[:10]:
        continue
    try:
        t = pq.ParquetFile(p).read(columns=["index_code", "close"]).to_pandas()
    except:
        t = pq.read_table(p, columns=["index_code", "close"]).to_pandas()
    t["_date"] = pd.Timestamp(d)
    idx_rows.append(t)
idx_close = (
    pd.concat(idx_rows, ignore_index=True).pivot_table(
        index="_date", columns="index_code", values="close"
    )
    if idx_rows
    else pd.DataFrame()
)
print(f"  Index close: {idx_close.shape}")

# Consolidated factors (financial: yearly/quarterly → forward-fill to daily)
print("Load consolidated factors...", flush=True)
FF = {}
for name in [
    "f_score",
    "yoy_np_q",
    "yoy_or_q",
    "yoy_eps",
    "growth",
    "roa1",
    "roa2",
    "ocfp",
    "eq_offser",
    "delta_margin",
    "delta_turn",
]:
    df = get_consolidated_factor(name, START, END)
    if not df.empty:
        # Forward-fill: each value stays valid until next update
        df = df.reindex(close.index, method="ffill")
        FF[name] = df
        print(f"  {name}: {df.shape}", flush=True)
    else:
        print(f"  {name}: empty", flush=True)


def bt(cp, fp, tk=30, rb="weekly", mn=5):
    cfg = FactorStrategyConfig(
        top_k=tk, rebalance=rb, direction="long", min_names=mn, enforce_t_plus_1=False
    )
    r = run_factor_strategy_backtest(cp, fp, config=cfg)
    return {
        "ann": r.result.annual_return or 0,
        "sharpe": r.result.sharpe_ratio or 0,
        "dd": r.result.max_drawdown or 0,
        "tot": r.result.total_return or 0,
    }


def per_date_screener(screener, tk, rb, mn=5):
    """Build factor panel by applying screener per date."""
    common = close.index
    for p in [pe_p, pb_p, mc_p]:
        if not p.empty:
            common = common.intersection(p.index)
    f = close.loc[common].copy() * np.nan
    for dt in common:
        kw = {
            "pe": pe_p.loc[dt] if not pe_p.empty else pd.Series(dtype=float),
            "pb": pb_p.loc[dt] if not pb_p.empty else pd.Series(dtype=float),
            "mc": mc_p.loc[dt] if not mc_p.empty else pd.Series(dtype=float),
            "cmc": cmc_p.loc[dt] if not cmc_p.empty else pd.Series(dtype=float),
        }
        # Add consolidated factors
        for name, df in FF.items():
            if not df.empty and dt in df.index:
                kw[name] = df.loc[dt]
            else:
                kw[name] = pd.Series(dtype=float)
        try:
            sel = screener(**kw)
            if sel is not None and len(sel) > 0:
                valid = [s for s in sel if s in close.columns and s in f.columns]
                if valid:
                    f.loc[dt, valid] = 1.0
        except:
            pass
    return f.fillna(0)


R = {}

# ── Baseline ──
print("BL: EW all stocks", flush=True)
R["BL_EW"] = bt(
    close, pd.DataFrame(1.0, index=close.index, columns=close.columns), tk=9999, mn=1
)
print(f"  {R['BL_EW']}")

# ── S1: ETF折溢价 (skip — fund_nav only 2026) ──
print("S1: ETF折溢价 (NAV data only 2026, skip)", flush=True)
R["S1_ETF_Premium"] = {"error": "fund_nav only has 2026 data"}

# ── S2: ETF动量 ──
print("S2: ETF动量", flush=True)
try:
    f2 = etf_close.copy() * np.nan
    for c in etf_close.columns:
        s = etf_close[c].dropna()
        if len(s) < 34:
            continue
        y = np.log(s.values)
        x = np.arange(len(y))
        sl = np.polyfit(x, y, 1)[0]
        ar = math.expm1(sl * 250)
        pred = sl * x + np.polyfit(x, y, 1)[1]
        ssr = np.sum((y - pred) ** 2)
        sst = np.sum((y - np.mean(y)) ** 2) or 1e-10
        f2.loc[s.index, c] = ar * (1 - ssr / sst)
    f2 = f2.rank(axis=1, pct=True).fillna(0)
    R["S2_ETF_Momentum"] = bt(etf_close, f2, tk=3, rb="monthly", mn=1)
except Exception as e:
    R["S2_ETF_Momentum"] = {"error": str(e)}
print(f"  {R['S2_ETF_Momentum']}")

# ── S3: 指数动量 ──
print("S3: 指数动量", flush=True)
tgts = [c for c in ["000300.SH", "000905.SH", "399006.SZ"] if c in idx_close.columns]
try:
    R["S3_Index_Momentum"] = bt(
        idx_close[tgts],
        idx_close[tgts].pct_change(29).rank(axis=1, pct=True).fillna(0),
        tk=1,
        mn=1,
    )
except Exception as e:
    R["S3_Index_Momentum"] = {"error": str(e)}
print(f"  {R['S3_Index_Momentum']}")


# ── S4: F-Score (uses REAL f_score) ──
def s4(f_score, **kw):
    fs = f_score.dropna()
    if len(fs) < 30:
        return None
    return fs.nlargest(int(len(fs) * 0.2)).index.tolist()  # top 20% by F-Score


# ── S5: 微盘 (bottom 5% by mcap) ──
def s5(cmc, **kw):
    c = cmc.dropna()
    if len(c) < 100:
        return None
    return c.nsmallest(max(5, int(len(c) * 0.05))).index.tolist()


# ── S6: 多因子分位 (ROE>median → PB<median → small cap) ──
# Uses REAL roa1 + yoy_np_q + pb_ratio + mcap
def s6(roa1, pb, mc, **kw):
    r = roa1.dropna()
    p = pb.dropna()
    c = mc.dropna()
    both = r.index.intersection(p.index).intersection(c.index)
    if len(both) < 100:
        return None
    r1 = both[r[both] > r[both].median()]
    if len(r1) < 10:
        return None
    r2 = r1[p[r1] < p[r1].median()]
    if len(r2) < 5:
        return None
    n = max(5, int(len(r2) * 0.1))
    r3 = c[r2].nsmallest(n).index if len(r2) > n else r2
    return r3.tolist()


# ── S7: PEG+成长 (real yoy_eps + growth + small cap) ──
def s7(yoy_eps, growth, mc, **kw):
    ye = yoy_eps.dropna()
    g = growth.dropna()
    c = mc.dropna()
    both = ye.index.intersection(g.index).intersection(c.index)
    if len(both) < 100:
        return None
    growth_top = both[g[both] > g[both].quantile(0.7)]
    peg = growth_top[ye[growth_top] > ye[growth_top].median()]
    if len(peg) < 3:
        return None
    return c[peg].nsmallest(max(4, min(10, len(peg)))).index.tolist()


# ── S8: PB-POE大盘 (big cap, PB<20, PE<20) ──
def s8(pe, pb, mc, **kw):
    p = pe.dropna()
    b = pb.dropna()
    c = mc.dropna()
    both = p.index.intersection(b.index).intersection(c.index)
    if len(both) < 50:
        return None
    large = c.nlargest(max(50, int(len(c) * 0.2))).index.intersection(both)
    if len(large) < 5:
        return None
    pass1 = large[(p[large] > 0) & (p[large] < 20) & (b[large] < 20)]
    if len(pass1) < 3:
        return None
    score = (100 / p[pass1].clip(lower=0.01)) - b[pass1]
    return score.nlargest(min(100, len(score))).index.tolist()


# ── S9: 高增长+PEG (REAL yoy_np_q + yoy_or_q) ──
def s9(yoy_np_q, yoy_or_q, pe, mc, **kw):
    npg = yoy_np_q.dropna()
    org = yoy_or_q.dropna()
    p = pe.dropna()
    c = mc.dropna()
    both = npg.index.intersection(org.index).intersection(p.index).intersection(c.index)
    if len(both) < 100:
        return None
    # Revenue YoY >= 15%
    rev_growth = both[org[both] >= 0.15]
    if len(rev_growth) < 10:
        return None
    # Profit growth > 0
    prof_growth = rev_growth[npg[rev_growth] > 0]
    if len(prof_growth) < 5:
        return None
    # PEG = PE / (profit_growth * 100), PEG ≤ 1
    pv = p[prof_growth] / (npg[prof_growth] * 100).clip(lower=0.01)
    peg_ok = prof_growth[pv <= 1.0]
    if len(peg_ok) < 3:
        return None
    return c[peg_ok].nsmallest(min(10, len(peg_ok))).index.tolist()


# ── S10: 三轮筛选 (REAL growth factor) ──
def s10(pe, pb, growth, **kw):
    p = pe.dropna()
    b = pb.dropna()
    g = growth.dropna()
    both = p.index.intersection(b.index).intersection(g.index)
    if len(both) < 200:
        return None
    r1 = both[(p[both] > 0) & (p[both] < 25)]  # PE > 0, PE < 25
    if len(r1) < 100:
        return None
    r2 = b[r1].nsmallest(100).index  # PB top 100
    r3 = (
        g[r2].nlargest(50).index if len(g[r2].dropna()) > 50 else r2[:50]
    )  # Growth top 50
    return r3.tolist()


for name, fn, tk, rb in [
    ("S4_FScore_RSRS", s4, 30, "monthly"),
    ("S5_MicroCap_Consistency", s5, 10, "weekly"),
    ("S6_MultiFactor_Quantile", s6, 10, "weekly"),
    ("S7_PEG_Growth", s7, 4, "weekly"),
    ("S8_PB_POE_MA", s8, 5, "monthly"),
    ("S9_HighGrowth_PEG", s9, 10, "weekly"),
    ("S10_ThreeRound_Screen", s10, 50, "weekly"),
]:
    print(name, end=" ", flush=True)
    try:
        R[name] = bt(close, per_date_screener(fn, tk, rb), tk=tk, rb=rb)
    except Exception as e:
        import traceback

        traceback.print_exc()
        R[name] = {"error": str(e)}
    print(R[name])

# ── Summary ──
print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)
rows = [
    {
        "Strategy": n,
        "AnnRet": f"{r.get('ann', 0):+.2%}" if "ann" in r else "ERR",
        "Sharpe": f"{r.get('sharpe', 0):.2f}" if "sharpe" in r else "ERR",
        "MaxDD": f"{r.get('dd', 0):.2%}" if "dd" in r else "ERR",
        "TotRet": f"{r.get('tot', 0):+.2%}" if "tot" in r else "ERR",
    }
    for n, r in R.items()
]
print(pd.DataFrame(rows).to_string(index=False))

with open(str(OUT / "results.json"), "w") as f:
    json.dump(R, f, indent=2, default=str)
with open(str(OUT / "report.md"), "w") as f:
    f.write("# 10 策略迁移回测结果 (真实因子)\n\n")
    f.write(f"区间: {START} ~ {END}\n\n")
    f.write("| 策略 | 年化 | 夏普 | 最大回撤 | 总收益 | 说明 |\n")
    f.write("|---|---:|---:|---:|---:|---|\n")
    for n, r in R.items():
        if "error" in r:
            f.write(f"| {n} | ❌ {r['error']} | — | — | — | 数据不足 |\n")
        else:
            src = {
                "S2": "ETF量价",
                "S3": "指数量价",
                "S4": "consolidated f_score",
                "S5": "stock_valuation cmc",
                "S6": "consolidated roa1+val pb/mc",
                "S7": "consolidated yoy_eps+growth",
                "S8": "stock_valuation pe/pb/mc",
                "S9": "consolidated yoy_np_q+yoy_or_q",
                "S10": "consolidated growth+pe+pb",
            }.get(n.split("_")[0], "")
            f.write(
                f"| {n} | {r['ann']:+.2%} | {r['sharpe']:.2f} | {r['dd']:.2%} | {r['tot']:+.2%} | {src} |\n"
            )

print(f"\nReport: {OUT / 'report.md'}")
