#!/usr/bin/env python3
"""Run real backtests for all 10 migration strategies."""

import json
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.core import FactorCache

START, END = "2020-01-02", "2025-12-31"
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading market data...", flush=True)
cache = FactorCache()
close_all = cache.load_market_panel(START, END)["close"]
print(f"  stock close: {close_all.shape}")


# ETF
def load_daily_panel(base):
    dfs = []
    for p in sorted(base.glob("date=*/*.parquet")):
        d = p.parent.name.split("=")[1][:10]
        if d < START[:10] or d > END[:10]:
            continue
        try:
            pf = pq.ParquetFile(p)
            t = pf.read().to_pandas()
        except:
            t = pq.read_table(p).to_pandas()
        t["_date"] = pd.Timestamp(d)
        dfs.append(t)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def panel(dft, idx_col, val_col="close"):
    if dft.empty:
        return pd.DataFrame()
    return dft.pivot_table(index="_date", columns=idx_col, values=val_col)


etf_raw = load_daily_panel(Path("data_cache/market_data/daily/etf_hist"))
etf_close = panel(etf_raw, "etf_code", "close")
etf_amt = panel(etf_raw, "etf_code", "amount")
print(f"  etf close: {etf_close.shape}")

idx_raw = load_daily_panel(Path("data_cache/market_data/daily/index_daily"))
idx_close = panel(idx_raw, "index_code", "close")
print(f"  index close: {idx_close.shape}")

val_raw = load_daily_panel(Path("data_cache/market_data/daily/stock_valuation"))
pe_pivot = panel(val_raw, "symbol", "pe_ratio")
pb_pivot = panel(val_raw, "symbol", "pb_ratio")
mc_pivot = panel(val_raw, "symbol", "market_cap")
cmc_pivot = panel(val_raw, "symbol", "circulating_market_cap")
print(f"  pe: {pe_pivot.shape}  pb: {pb_pivot.shape}  mc: {mc_pivot.shape}")


# Backtest helper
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


# ── Baseline ──
print("\nBL: EW market baseline...")
R = {
    "BL_Market_EW": bt(
        close_all,
        pd.DataFrame(1.0, index=close_all.index, columns=close_all.columns),
        tk=5000,
        mn=1,
    )
}

# ── S1: ETF折溢价 ──
print("S1: ETF折溢价套利...")
try:
    nav_raw = load_daily_panel(Path("data_cache/market_data/daily/fund_nav"))
    nav_p = (
        nav_raw.pivot_table(index="_date", columns="code", values="unit_nav")
        if not nav_raw.empty
        else pd.DataFrame()
    )
    if etf_close.empty or nav_p.empty:
        R["S1_ETF_Premium"] = {"error": "no ETF/NAV data"}
    else:
        cm = {}
        for ec in etf_close.columns:
            pref = ec[:6]
            for nc in nav_p.columns:
                if nc.startswith(pref):
                    cm[ec] = nc
                    break
        if cm:
            ck = list(cm.keys())
            cd = etf_close.index.intersection(nav_p.index)
            prem = pd.DataFrame(0.0, index=cd, columns=ck)
            for ec, nc in cm.items():
                prem[ec] = etf_close.loc[cd, ec].values / nav_p.loc[cd, nc].values - 1
            R["S1_ETF_Premium"] = bt(etf_close.loc[cd, ck], -prem.fillna(0), tk=3, mn=1)
        else:
            R["S1_ETF_Premium"] = {"error": "code mismatch"}
except Exception as e:
    R["S1_ETF_Premium"] = {"error": str(e)}
print(f"  -> {R['S1_ETF_Premium']}")

# ── S2: ETF动量 ──
print("S2: ETF动量轮动...")
try:
    f2 = etf_close.copy() * np.nan
    for col in etf_close.columns:
        s = etf_close[col].dropna()
        if len(s) < 34:
            continue
        y = np.log(s.values)
        x = np.arange(len(y))
        sl = np.polyfit(x, y, 1)[0]
        ar = math.expm1(sl * 250)
        pred = sl * x + np.polyfit(x, y, 1)[1]
        ssr = np.sum((y - pred) ** 2)
        sst = np.sum((y - np.mean(y)) ** 2) or 1e-10
        f2.loc[s.index, col] = ar * (1 - ssr / sst)
    f2 = f2.rank(axis=1, pct=True).fillna(0)
    R["S2_ETF_Momentum"] = bt(etf_close, f2, tk=3, rb="monthly", mn=1)
except Exception as e:
    R["S2_ETF_Momentum"] = {"error": str(e)}
print(f"  -> {R['S2_ETF_Momentum']}")

# ── S3: 指数动量 ──
print("S3: 指数动量+RSRS...")
tgts = [c for c in ["000300.SH", "000905.SH", "399006.SZ"] if c in idx_close.columns]
try:
    c3 = idx_close[tgts]
    f3 = c3.pct_change(29).rank(axis=1, pct=True).fillna(0)
    R["S3_Index_Momentum"] = bt(c3, f3, tk=1, rb="weekly", mn=1)
except Exception as e:
    R["S3_Index_Momentum"] = {"error": str(e)}
print(f"  -> {R['S3_Index_Momentum']}")


# ── S4-S10: per-date screening ──
def screen_fac(screener, tk, rb, mn=5):
    common = close_all.index
    for p in [pe_pivot, pb_pivot, mc_pivot]:
        common = common.intersection(p.index) if not p.empty else common
    f = close_all.loc[common].copy() * np.nan
    for dt in common:
        kw = {}
        for pn, pv in [
            ("pe", pe_pivot),
            ("pb", pb_pivot),
            ("mc", mc_pivot),
            ("cmc", cmc_pivot),
        ]:
            kw[pn] = pv.loc[dt] if not pv.empty else pd.Series(dtype=float)
        sel = screener(**kw)
        if sel is not None and len(sel) > 0:
            valid = [s for s in sel if s in close_all.columns and s in f.columns]
            if valid:
                f.loc[dt, valid] = 1.0
    f = f.fillna(0)
    return bt(close_all.loc[f.index], f, tk=tk, rb=rb, mn=mn)


s4 = lambda pe, pb, **kw: (
    (lambda qual: qual.nlargest(30).index.tolist() if len(qual) > 30 else None)(
        (1 / pe.dropna().clip(lower=0.01)) - pb.dropna()
    )
    if len(pe.dropna().index.intersection(pb.dropna().index)) >= 30
    else None
)

s5 = lambda cmc, **kw: (
    lambda c: (
        c.nsmallest(max(5, int(len(c) * 0.05))).index.tolist()
        if len(c) >= 100
        else None
    )
)(cmc.dropna())


def s6(pe, pb, mc, **kw):
    both = (
        pe.dropna()
        .index.intersection(pb.dropna().index)
        .intersection(mc.dropna().index)
    )
    if len(both) < 100:
        return None
    r1 = both[pe[both] < pe[both].median()]
    r2 = r1[pb[r1] < pb[r1].median()]
    n = max(5, int(len(r2) * 0.1))
    return mc[r2].nsmallest(n).index.tolist() if len(r2) > n else r2.tolist()


def s7(pe, pb, mc, **kw):
    both = (
        pe.dropna()
        .index.intersection(pb.dropna().index)
        .intersection(mc.dropna().index)
    )
    if len(both) < 100:
        return None
    g = both[pe[both] < pe[both].quantile(0.3)]
    peg = g[pb[g] < pb[g].median()]
    return (
        mc[peg].nsmallest(max(4, int(min(10, len(peg))))).index.tolist()
        if len(peg) > 0
        else None
    )


def s8(pe, pb, mc, **kw):
    both = (
        pe.dropna()
        .index.intersection(pb.dropna().index)
        .intersection(mc.dropna().index)
    )
    if len(both) < 50:
        return None
    large = mc.nlargest(max(50, int(len(mc.dropna()) * 0.2))).index.intersection(both)
    if len(large) < 5:
        return None
    pass1 = large[(pe[large] > 0) & (pe[large] < 20) & (pb[large] < 20)]
    if len(pass1) < 3:
        return None
    score = (100 / pe[pass1].clip(lower=0.01)) - pb[pass1]
    return score.nlargest(min(100, len(score))).index.tolist()


def s9(pe, pb, mc, **kw):
    both = (
        pe.dropna()
        .index.intersection(pb.dropna().index)
        .intersection(mc.dropna().index)
    )
    if len(both) < 100:
        return None
    hi = both[(pe[both] > 0) & (pe[both] < 30)]
    if len(hi) < 5:
        return None
    pv = pe[hi] ** 2 / 100
    ok = hi[pv <= 1.0]
    if len(ok) < 3:
        return None
    return mc[ok].nsmallest(min(10, len(ok))).index.tolist()


def s10(pe, pb, **kw):
    both = pe.dropna().index.intersection(pb.dropna().index)
    if len(both) < 200:
        return None
    r1 = both[pe[both] < 25]
    if len(r1) < 100:
        return None
    r2 = pb[r1].nsmallest(100).index
    return pe[r2].nsmallest(50).index.tolist()


for name, fn, tk, rb in [
    ("S4_FScore_RSRS", s4, 30, "monthly"),
    ("S5_MicroCap_Consistency", s5, 10, "weekly"),
    ("S6_MultiFactor_Quantile", s6, 10, "weekly"),
    ("S7_PEG_Growth_RSRS", s7, 4, "weekly"),
    ("S8_PB_POE_MA", s8, 5, "monthly"),
    ("S9_HighGrowth_PEG", s9, 10, "weekly"),
    ("S10_ThreeRound_Screen", s10, 50, "weekly"),
]:
    print(f"{name}...", end=" ", flush=True)
    try:
        R[name] = screen_fac(fn, tk, rb)
    except Exception as e:
        R[name] = {"error": str(e)}
    print(f"{R[name]}")

# ── Summary ──
print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)
rows = [
    {
        "Strategy": n,
        "AnnRet": f"{r['ann']:+.2%}" if "ann" in r else "ERR",
        "Sharpe": f"{r['sharpe']:.2f}" if "sharpe" in r else "ERR",
        "MaxDD": f"{r['dd']:.2%}" if "dd" in r else "ERR",
        "TotRet": f"{r['tot']:+.2%}" if "tot" in r else "ERR",
    }
    for n, r in R.items()
]
print(pd.DataFrame(rows).to_string(index=False))

with open(str(OUT / "results.json"), "w") as f:
    json.dump(R, f, indent=2, default=str)
print(f"\nSaved: {OUT}")
