#!/usr/bin/env python3
"""Drive real backtests for all 10 migration strategies.
Each strategy receives real market data via run_factor_strategy_backtest.
"""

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

pd.set_option("display.width", 160)
START, END = "2020-01-02", "2025-12-31"
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)


def load_panel(base, code_col="code", val="close", min_date="2020-01-02"):
    dfs = []
    for p in sorted(base.glob("date=*/*.parquet")):
        d = p.parent.name.split("=")[1][:10]
        if d < min_date or d > END:
            continue
        try:
            pf = pq.ParquetFile(p)
            t = pf.read().to_pandas()
        except:
            t = pq.read_table(p).to_pandas()
        t["_date"] = pd.Timestamp(d)
        dfs.append(t)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def to_panel(df, idx_col, val="close"):
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(index="_date", columns=idx_col, values=val)


print("Load data...", flush=True)
close_all = FactorCache().load_market_panel(START, END)["close"]
print(f"  A-share close: {close_all.shape}")

etf = to_panel(
    load_panel(Path("data_cache/market_data/daily/etf_hist"), "etf_code"), "etf_code"
)
print(f"  ETF close: {etf.shape}")

idx = to_panel(
    load_panel(Path("data_cache/market_data/daily/index_daily"), "index_code"),
    "index_code",
)
print(f"  Index close: {idx.shape}")

nav_raw = load_panel(Path("data_cache/market_data/daily/fund_nav"), "code", "unit_nav")
nav = to_panel(nav_raw, "code", "unit_nav") if not nav_raw.empty else pd.DataFrame()
print(f"  Fund NAV: {nav.shape}")

val = {}
for k in ["pe_ratio", "pb_ratio", "market_cap", "circulating_market_cap"]:
    raw = load_panel(Path("data_cache/market_data/daily/stock_valuation"), "symbol", k)
    val[k] = to_panel(raw, "symbol", k) if not raw.empty else pd.DataFrame()
print(f"  Valuation: { {k: v.shape for k, v in val.items()} }")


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


R = {}

# ── Baseline ──
print("BL: EW", flush=True)
R["BL_EW"] = bt(
    close_all,
    pd.DataFrame(1.0, index=close_all.index, columns=close_all.columns),
    tk=9999,
    mn=1,
)
print(f"  {R['BL_EW']}")

# ── S1 ETF折溢价 ──
print("S1", flush=True)
if etf.empty or nav.empty:
    R["S1_ETF_Premium"] = {"error": "no ETF/NAV data"}
else:
    try:
        cm = {}
        for ec in etf.columns:
            pref = ec[:6]
            for nc in nav.columns:
                if nc.startswith(pref):
                    cm[ec] = nc
                    break
        if cm:
            ck = list(cm.keys())
            cd = etf.index.intersection(nav.index)
            prem = pd.DataFrame(0.0, index=cd, columns=ck)
            for ec, nc in cm.items():
                prem[ec] = etf.loc[cd, ec].values / nav.loc[cd, nc].values - 1
            R["S1_ETF_Premium"] = bt(etf.loc[cd, ck], -prem.fillna(0), tk=3, mn=1)
        else:
            R["S1_ETF_Premium"] = {"error": "code mismatch"}
    except Exception as e:
        R["S1_ETF_Premium"] = {"error": str(e)}
print(f"  {R.get('S1_ETF_Premium', '')}")

# ── S2 ETF动量 ──
print("S2", flush=True)
try:
    f2 = etf.copy() * np.nan
    for c in etf.columns:
        s = etf[c].dropna()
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
    R["S2_ETF_Momentum"] = bt(
        etf, f2.rank(axis=1, pct=True).fillna(0), tk=3, rb="monthly", mn=1
    )
except Exception as e:
    R["S2_ETF_Momentum"] = {"error": str(e)}
print(f"  {R['S2_ETF_Momentum']}")

# ── S3 指数动量 ──
print("S3", flush=True)
tgts = [c for c in ["000300.SH", "000905.SH", "399006.SZ"] if c in idx.columns]
try:
    R["S3_Index_Momentum"] = bt(
        idx[tgts], idx[tgts].pct_change(29).rank(axis=1, pct=True).fillna(0), tk=1, mn=1
    )
except Exception as e:
    R["S3_Index_Momentum"] = {"error": str(e)}
print(f"  {R['S3_Index_Momentum']}")


# ── S4-S10: per-date screeners ──
def build_factor(screener, close_panel, val_dicts):
    common = close_panel.index
    for v in val_dicts.values():
        if not v.empty:
            common = common.intersection(v.index)
    f = close_panel.loc[common].copy() * np.nan
    for dt in common:
        kw = {
            k: v.loc[dt] if not v.empty else pd.Series(dtype=float)
            for k, v in val_dicts.items()
        }
        try:
            sel = screener(**kw)
            if sel is not None and len(sel) > 0:
                valid = [s for s in sel if s in close_panel.columns and s in f.columns]
                if valid:
                    f.loc[dt, valid] = 1.0
        except:
            pass
    return f.fillna(0)


def s4(pe_ratio, pb_ratio, **kw):
    both = pe_ratio.dropna().index.intersection(pb_ratio.dropna().index)
    if len(both) < 30:
        return None
    qual = (1 / pe_ratio[both].clip(lower=0.01)) - pb_ratio[both]
    return qual.nlargest(30).index.tolist()


def s5(circulating_market_cap, **kw):
    c = circulating_market_cap.dropna()
    if len(c) < 100:
        return None
    return c.nsmallest(max(5, int(len(c) * 0.05))).index.tolist()


def s6(pe_ratio, pb_ratio, market_cap, **kw):
    both = (
        pe_ratio.dropna()
        .index.intersection(pb_ratio.dropna().index)
        .intersection(market_cap.dropna().index)
    )
    if len(both) < 100:
        return None
    r1 = both[pe_ratio[both] < pe_ratio[both].median()]
    r2 = r1[pb_ratio[r1] < pb_ratio[r1].median()]
    n = max(5, int(len(r2) * 0.1))
    return market_cap[r2].nsmallest(n).index.tolist() if len(r2) > n else r2.tolist()


def s7(pe_ratio, pb_ratio, market_cap, **kw):
    both = (
        pe_ratio.dropna()
        .index.intersection(pb_ratio.dropna().index)
        .intersection(market_cap.dropna().index)
    )
    if len(both) < 100:
        return None
    g = both[pe_ratio[both] < pe_ratio[both].quantile(0.3)]
    peg = g[pb_ratio[g] < pb_ratio[g].median()]
    return (
        market_cap[peg].nsmallest(max(4, min(10, len(peg)))).index.tolist()
        if len(peg) > 0
        else None
    )


def s8(pe_ratio, pb_ratio, market_cap, **kw):
    both = (
        pe_ratio.dropna()
        .index.intersection(pb_ratio.dropna().index)
        .intersection(market_cap.dropna().index)
    )
    if len(both) < 50:
        return None
    large = market_cap.nlargest(
        max(50, int(len(market_cap.dropna()) * 0.2))
    ).index.intersection(both)
    if len(large) < 5:
        return None
    pass1 = large[
        (pe_ratio[large] > 0) & (pe_ratio[large] < 20) & (pb_ratio[large] < 20)
    ]
    if len(pass1) < 3:
        return None
    score = (100 / pe_ratio[pass1].clip(lower=0.01)) - pb_ratio[pass1]
    return score.nlargest(min(100, len(score))).index.tolist()


def s9(pe_ratio, pb_ratio, market_cap, **kw):
    both = (
        pe_ratio.dropna()
        .index.intersection(pb_ratio.dropna().index)
        .intersection(market_cap.dropna().index)
    )
    if len(both) < 100:
        return None
    hi = both[(pe_ratio[both] > 0) & (pe_ratio[both] < 30)]
    if len(hi) < 5:
        return None
    pv = pe_ratio[hi] ** 2 / 100
    ok = hi[pv <= 1.0]
    if len(ok) < 3:
        return None
    return market_cap[ok].nsmallest(min(10, len(ok))).index.tolist()


def s10(pe_ratio, pb_ratio, **kw):
    both = pe_ratio.dropna().index.intersection(pb_ratio.dropna().index)
    if len(both) < 200:
        return None
    r1 = both[pe_ratio[both] < 25]
    if len(r1) < 100:
        return None
    r2 = pb_ratio[r1].nsmallest(100).index
    return pe_ratio[r2].nsmallest(50).index.tolist()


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
        R[name] = bt(close_all, build_factor(fn, close_all, val), tk=tk, rb=rb)
    except Exception as e:
        R[name] = {"error": str(e)}
    print(R[name])

# ── Summary ──
print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
rows = []
for n, r in R.items():
    rows.append(
        {
            "Strategy": n,
            "AnnRet": f"{r.get('ann', 0):+.2%}" if "ann" in r else "ERR",
            "Sharpe": f"{r.get('sharpe', 0):.2f}" if "sharpe" in r else "ERR",
            "MaxDD": f"{r.get('dd', 0):.2%}" if "dd" in r else "ERR",
            "TotRet": f"{r.get('tot', 0):+.2%}" if "tot" in r else "ERR",
        }
    )
print(pd.DataFrame(rows).to_string(index=False))

with open(str(OUT / "results.json"), "w") as f:
    json.dump(R, f, indent=2, default=str)
print(f"\nSaved: {OUT}")
