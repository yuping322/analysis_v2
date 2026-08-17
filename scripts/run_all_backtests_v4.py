#!uv run python3
"""Run all 10 migrated strategy backtests in parallel sub-processes."""

import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

START, END = "2018-01-01", "2025-12-31"
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)

import glob as g

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)


def read_panel(base, col_vals=["close"]):
    """Read date x code panel from parquet partitions, handling schema mismatch."""
    files = sorted(g.glob(str(base / "date=*" / "*.parquet")))
    rows = []
    for fp in files:
        try:
            pf = pq.ParquetFile(fp)
            tbl = pf.read()
        except Exception:
            tbl = pq.read_table(fp)
        df = tbl.to_pandas()
        date_str = fp.split("date=")[1].split("/")[0]
        df["_date"] = pd.Timestamp(date_str)
        rows.append(df)
    full = pd.concat(rows, ignore_index=True)
    full = full[(full["_date"] >= START) & (full["_date"] <= END)]
    panels = {}
    for cv in col_vals:
        if cv in full.columns:
            panels[cv] = full.pivot_table(
                index="_date",
                columns="symbol" if "symbol" in full.columns else "etf_code",
                values=cv,
            )
    return panels


def bt(close_panel, factor, **kw):
    cfg = FactorStrategyConfig(
        top_k=kw.get("tk", 30),
        rebalance=kw.get("rb", "weekly"),
        direction="long",
        min_names=kw.get("mn", 5),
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


print("=" * 60)
print("Running all 10 strategy backtests")
print("=" * 60)

# ── Load data ──
print("\nLoading data...")
stock_panels = read_panel(
    Path("data_cache/market_data/daily/stock_valuation"),
    col_vals=["pe_ratio", "pb_ratio", "market_cap", "circulating_market_cap"],
)
close_stock = stock_panels.get("pe_ratio", pd.DataFrame()) * np.nan  # placeholder shape
print(
    f"  val panels: { {k: (v.shape if hasattr(v, 'shape') else None) for k, v in stock_panels.items()} }"
)

# Also load close from FactorCache market panel
from analysis_v2.core import FactorCache

cache = FactorCache()
oclv = cache.load_market_panel(START, END)
close_all = oclv["close"]
print(f"  stock close: {close_all.shape}")

# ETF
etf = read_panel(
    Path("data_cache/market_data/daily/etf_hist"), col_vals=["close", "amount"]
)
etf_close = etf.get("close", pd.DataFrame())
etf_amt = etf.get("amount", pd.DataFrame())
print(f"  etf close: {etf_close.shape}")


# Index
def read_panel_v2(base, col_vals, code_col="code"):
    files = sorted(g.glob(str(base / "date=*" / "*.parquet")))
    rows = []
    for fp in files:
        try:
            pf = pq.ParquetFile(fp)
            tbl = pf.read()
        except:
            tbl = pq.read_table(fp)
        df = tbl.to_pandas()
        date_str = fp.split("date=")[1].split("/")[0]
        df["_date"] = pd.Timestamp(date_str)
        rows.append(df)
    full = pd.concat(rows, ignore_index=True)
    full = full[(full["_date"] >= START) & (full["_date"] <= END)]
    panels = {}
    for cv in col_vals:
        if cv in full.columns:
            panels[cv] = full.pivot_table(index="_date", columns=code_col, values=cv)
    return panels


idx = read_panel_v2(
    Path("data_cache/market_data/daily/index_daily"),
    col_vals=["close", "high", "low"],
    code_col="index_code",
)
idx_close = idx.get("close", pd.DataFrame())
print(f"  index close: {idx_close.shape}")

# Fund NAV
nav = read_panel(
    Path("data_cache/market_data/daily/fund_nav"), col_vals=["unit_nav", "adj_nav"]
)
nav_panel = nav.get("unit_nav", nav.get("adj_nav", pd.DataFrame()))
print(f"  fund nav: {nav_panel.shape}")

results = {}

# ═══ Baseline ═══
print("\nBL: 等权全A...")
bl = bt(
    close_all,
    pd.DataFrame(1.0, index=close_all.index, columns=close_all.columns),
    tk=5000,
    rb="weekly",
    mn=1,
)
results["BL_Market_EW"] = bl
print(
    f"  ann={bl['ann']:+.2%} sharpe={bl['sharpe']:.2f} dd={bl['dd']:.2%} tot={bl['tot']:+.2%}"
)

# ═══ S1: ETF折溢价 ═══
print("\nS1 ETF折溢价套利...")
try:
    if etf_close.empty or nav_panel.empty:
        results["S1_ETF_Premium"] = {"error": "no ETF/NAV data"}
    else:
        code_map = {}
        for ec in etf_close.columns:
            p = ec[:6]
            for nc in nav_panel.columns:
                if nc.startswith(p):
                    code_map[ec] = nc
                    break
        if code_map:
            ckeys = list(code_map.keys())
            cd = etf_close.index.intersection(nav_panel.index)
            prem = pd.DataFrame(0.0, index=cd, columns=ckeys)
            for ec, nc in code_map.items():
                if ec in etf_close.columns and nc in nav_panel.columns:
                    prem[ec] = (
                        etf_close.loc[cd, ec].values / nav_panel.loc[cd, nc].values - 1
                    )
            f1 = -prem.fillna(0)
            results["S1_ETF_Premium"] = bt(
                etf_close.loc[cd, ckeys], f1, tk=3, rb="weekly", mn=1
            )
        else:
            results["S1_ETF_Premium"] = {"error": "code mismatch"}
except Exception as e:
    results["S1_ETF_Premium"] = {"error": str(e)}
print(f"  -> {results['S1_ETF_Premium']}")

# ═══ S2: ETF动量 ═══
print("\nS2 ETF动量+EPO...")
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
        r2 = 1 - ssr / sst
        f2.loc[s.index, col] = ar * r2
    f2 = f2.rank(axis=1, pct=True).fillna(0)
    results["S2_ETF_Momentum_EPO"] = bt(etf_close, f2, tk=3, rb="monthly", mn=1)
except Exception as e:
    results["S2_ETF_Momentum_EPO"] = {"error": str(e)}
print(f"  -> {results['S2_ETF_Momentum_EPO']}")

# ═══ S3: 指数动量 ═══
print("\nS3 指数动量+RSRS...")
try:
    tgts = [
        c for c in ["000300.SH", "000905.SH", "399006.SZ"] if c in idx_close.columns
    ]
    c3 = idx_close[tgts]
    f3 = c3.pct_change(29).rank(axis=1, pct=True).fillna(0)
    results["S3_Index_Momentum"] = bt(c3, f3, tk=1, rb="weekly", mn=1)
except Exception as e:
    results["S3_Index_Momentum"] = {"error": str(e)}
print(f"  -> {results['S3_Index_Momentum']}")

# ═══ S4-S10: 用估值面板 ═══
pn = stock_panels  # shorthand
pe_p = pn.get("pe_ratio", pd.DataFrame())
pb_p = pn.get("pb_ratio", pd.DataFrame())
mcap_p = pn.get("market_cap", pd.DataFrame())
cmcap_p = pn.get("circulating_market_cap", pd.DataFrame())


def per_date_fac(screener, tk, rb, mn=5):
    common = close_all.index
    for p in [pe_p, pb_p, mcap_p]:
        if not p.empty:
            common = common.intersection(p.index)
    f = close_all.loc[common].copy() * np.nan
    for dt in common:
        kw = {}
        if not pe_p.empty:
            kw["pe"] = pe_p.loc[dt]
        if not pb_p.empty:
            kw["pb"] = pb_p.loc[dt]
        if not mcap_p.empty:
            kw["mc"] = mcap_p.loc[dt]
        if not cmcap_p.empty:
            kw["cmc"] = cmcap_p.loc[dt]
        sel = screener(**kw)
        if sel is not None and len(sel) > 0:
            valid = [s for s in sel if s in close_all.columns and s in f.columns]
            if valid:
                f.loc[dt, valid] = 1.0
    f = f.fillna(0)
    return bt(close_all.loc[f.index], f, tk=tk, rb=rb, mn=mn)


# S4: F-Score proxy
def s4(pe, pb, mc, **kw):
    both = pe.dropna().index.intersection(pb.dropna().index)
    if len(both) < 30:
        return None
    qual = (1 / pe[both].clip(lower=0.01)) - pb[both]
    return qual.nlargest(30).index.tolist()


# S5: Micro-cap
def s5(cmc, **kw):
    if cmc.empty:
        return None
    c = cmc.dropna()
    if len(c) < 100:
        return None
    return c.nsmallest(max(5, int(len(c) * 0.05))).index.tolist()


# S6: Multi-factor quantile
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
    r3 = mc[r2].nsmallest(n).index if len(r2) > n else r2
    return r3.tolist()


# S7: PEG+growth
def s7(pe, pb, mc, **kw):
    both = (
        pe.dropna()
        .index.intersection(pb.dropna().index)
        .intersection(mc.dropna().index)
    )
    if len(both) < 100:
        return None
    growth = both[pe[both] < pe[both].quantile(0.3)]
    peg = growth[pb[growth] < pb[growth].median()]
    small = mc[peg].nsmallest(max(4, min(10, len(peg)))).index
    return small.tolist()


# S8: PB-POE large cap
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


# S9: High growth PEG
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
    peg = pe[hi] ** 2 / 100
    ok = hi[peg <= 1.0]
    if len(ok) < 3:
        return None
    small = mc[ok].nsmallest(min(10, len(ok))).index
    return small.tolist()


# S10: Three-round screen
def s10(pe, pb, **kw):
    both = pe.dropna().index.intersection(pb.dropna().index)
    if len(both) < 200:
        return None
    r1 = both[pe[both] < 25]
    if len(r1) < 100:
        return None
    r2 = pb[r1].nsmallest(100).index
    r3 = pe[r2].nsmallest(50).index
    return r3.tolist()


screeners = [
    ("S4_FScore_RSRS_proxy", s4, 30, "monthly"),
    ("S5_Consistency_MicroCap", s5, 10, "weekly"),
    ("S6_MultiFactor_Quantile", s6, 10, "weekly"),
    ("S7_PEG_Growth_RSRS", s7, 4, "weekly"),
    ("S8_PB_POE_MA", s8, 5, "monthly"),
    ("S9_HighGrowth_PEG", s9, 10, "weekly"),
    ("S10_ThreeRound_Screen", s10, 50, "weekly"),
]

for name, fn, tk, rb in screeners:
    print(f"\n{name}...")
    try:
        results[name] = per_date_fac(fn, tk, rb)
    except Exception as e:
        import traceback

        traceback.print_exc()
        results[name] = {"error": str(e)}
    print(f"  -> {results[name]}")

# ═══ Summary ═══
print("\n\n" + "=" * 70)
print("FINAL RESULTS")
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
    f.write("# 10 策略迁移回测结果\n\n")
    f.write(f"区间: {START} ~ {END}\n\n")
    f.write("| 策略 | 年化 | 夏普 | 最大回撤 | 总收益 |\n|---|---:|---:|---:|---:|\n")
    for name, r in results.items():
        if "error" in r:
            f.write(f"| {name} | ❌ {r['error']} | — | — | — |\n")
        else:
            f.write(
                f"| {name} | {r['ann']:+.2%} | {r['sharpe']:.2f} | {r['dd']:.2%} | {r['tot']:+.2%} |\n"
            )
print(f"\nReport: {OUT / 'report.md'}")
