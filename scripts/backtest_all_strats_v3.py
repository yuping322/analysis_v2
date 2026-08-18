#!/usr/bin/env python3
"""10 策略迁移回测 - 真实 consolidated_v3_yearly 因子 + stock_valuation 估值因子.
分块计算 - 避免per-date循环低效.
"""

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ── Backtest engine ──
@dataclass
class BTConfig:
    top_k: int = 30
    rebalance: Literal["daily", "weekly", "monthly"] = "weekly"
    direction: Literal["long", "short", "long_short"] = "long"
    initial_capital: float = 1_000_000.0
    commission: float = 0.0003
    slippage: float = 0.0005
    stamp_tax: float = 0.001
    max_single_weight: float = 0.1
    enforce_t_plus_1: bool = False
    min_names: int = 5


def run_bt(close, factor, config=None):
    cfg = config or BTConfig()
    f, c = _align(factor, close)
    if f.empty or c.empty:
        return _empty()
    w = _weights(f, cfg)
    if cfg.enforce_t_plus_1:
        w = w.shift(1).fillna(0.0)
    w = _rebal(w, cfg.rebalance).reindex(index=c.index, columns=c.columns).fillna(0.0)
    ret = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * ret).sum(axis=1)
    to = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cr = cfg.commission + cfg.slippage
    net = gross - to * cr - cfg.stamp_tax * to.clip(lower=0.0) / 2.0
    eq = cfg.initial_capital * (1.0 + net).cumprod()
    return _res(net, eq, cfg)


def _align(f, c):
    f = f.copy()
    c = c.copy()
    f.index = pd.to_datetime(f.index)
    c.index = pd.to_datetime(c.index)
    i = f.index.intersection(c.index).sort_values()
    col = f.columns.intersection(c.columns)
    return f.loc[i, col].sort_index(), c.loc[i, col].sort_index()


def _weights(f, cfg):
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for d, row in f.iterrows():
        v = row.dropna()
        if len(v) < cfg.min_names:
            continue
        k = min(cfg.top_k, len(v))
        sel = v.nlargest(k).index if cfg.direction == "long" else v.nsmallest(k).index
        w.loc[d, sel] = min(1.0 / k, cfg.max_single_weight)
        g = w.loc[d].abs().sum()
        if g > 1.0:
            w.loc[d] /= g
    return w


def _rebal(w, rb):
    if rb == "daily":
        return w
    idx = w.index
    if rb == "weekly":
        m = pd.Series(idx.weekday == 4, index=idx)
    elif rb == "monthly":
        m = pd.Series(
            idx.to_series()
            .dt.to_period("M")
            .ne(idx.to_series().dt.to_period("M").shift(-1))
            .to_numpy(),
            index=idx,
        )
    else:
        m = pd.Series(True, index=idx)
    return w.where(m, np.nan).ffill().fillna(0.0)


def _res(ret, eq, cfg):
    tr = float(eq.iloc[-1] / eq.iloc[0] - 1) if len(eq) > 1 else 0.0
    yrs = max(len(ret) / 252.0, 1e-9)
    ar = float((1 + tr) ** (1 / yrs) - 1) if tr > -1 else -1.0
    vol = float(ret.std() * np.sqrt(252)) if len(ret) > 1 else 0.0
    sh = (
        float(ret.mean() / ret.std() * np.sqrt(252))
        if len(ret) > 1 and ret.std() > 1e-12
        else 0.0
    )
    dd = eq / eq.cummax() - 1.0
    mdd = float(dd.min()) if len(dd) else 0.0
    wr = float((ret > 0).mean()) if len(ret) else 0.0
    return {"ann": ar, "sharpe": sh, "dd": mdd, "tot": tr, "vol": vol, "wr": wr}


def _empty():
    return {"ann": 0.0, "sharpe": 0.0, "dd": 0.0, "tot": 0.0, "vol": 0.0, "wr": 0.0}


# ── Setup ──
START, END = "2020-01-02", "2025-12-31"
OUT = Path("data_cache/temp/backtest/strat_comparison_all")
OUT.mkdir(parents=True, exist_ok=True)

print("Load close...", flush=True)
from analysis_v2.core import FactorCache

close = FactorCache().load_market_panel(START, END)["close"]
close.columns = [c.upper() for c in close.columns]
print(f"  close: {close.shape}")


def load_panel(base, code_col, val):
    rows = []
    for p in sorted(base.glob("date=*/*.parquet")):
        d = p.parent.name.split("=")[1][:10]
        if d < START[:10] or d > END[:10]:
            continue
        try:
            t = pq.ParquetFile(p).read(columns=[code_col, val]).to_pandas()
        except:
            t = pq.read_table(p, columns=[code_col, val]).to_pandas()
        t["_date"] = pd.Timestamp(d)
        rows.append(t)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True).pivot_table(
        index="_date", columns=code_col, values=val
    )
    df.columns = [c.upper() for c in df.columns]
    return df


print("Load val panels...", flush=True)
pe_p = load_panel(
    Path("data_cache/market_data/daily/stock_valuation"), "symbol", "pe_ratio"
).reindex(close.index, method="ffill")
pb_p = load_panel(
    Path("data_cache/market_data/daily/stock_valuation"), "symbol", "pb_ratio"
).reindex(close.index, method="ffill")
mc_p = load_panel(
    Path("data_cache/market_data/daily/stock_valuation"), "symbol", "market_cap"
).reindex(close.index, method="ffill")
cmc_p = load_panel(
    Path("data_cache/market_data/daily/stock_valuation"),
    "symbol",
    "circulating_market_cap",
).reindex(close.index, method="ffill")
print(f"  pe:{pe_p.shape} pb:{pb_p.shape} mc:{mc_p.shape} cmc:{cmc_p.shape}")


# ETF & Index
def load_etf_idx(base, code_col):
    rows = []
    for p in sorted(base.glob("date=*/*.parquet")):
        d = p.parent.name.split("=")[1][:10]
        if d < START[:10] or d > END[:10]:
            continue
        try:
            t = pq.ParquetFile(p).read(columns=[code_col, "close"]).to_pandas()
        except:
            t = pq.read_table(p, columns=[code_col, "close"]).to_pandas()
        t["_date"] = pd.Timestamp(d)
        rows.append(t)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).pivot_table(
        index="_date", columns=code_col, values="close"
    )


etf_close = load_etf_idx(Path("data_cache/market_data/daily/etf_hist"), "etf_code")
idx_close = load_etf_idx(Path("data_cache/market_data/daily/index_daily"), "index_code")
print(f"  etf:{etf_close.shape} idx:{idx_close.shape}")

# Consolidated financial factors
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
]:
    rows = []
    for ydir in sorted(Path("data_cache/factors/consolidated_v3").iterdir()):
        if not ydir.is_dir():
            continue
        y = int(ydir.name)
        if y < int(START[:4]) - 1 or y > int(END[:4]):
            continue
        for fp in sorted(ydir.glob("*.parquet")):
            try:
                t = (
                    pq.ParquetFile(fp)
                    .read(columns=["symbol", "date", name])
                    .to_pandas()
                )
                t["date"] = pd.to_datetime(t["date"])
                t = t[(t["date"] >= START) & (t["date"] <= END)]
                rows.append(t)
            except:
                continue
    if rows:
        df = pd.concat(rows, ignore_index=True).pivot_table(
            index="date", columns="symbol", values=name
        )
        df.columns = [c.upper() for c in df.columns]
        df = df.reindex(close.index, method="ffill")
        FF[name] = df
        print(f"  {name}: {df.shape}", flush=True)


# Helper: run backtest
def bt(factor, cp=None, tk=30, rb="weekly", mn=5):
    cp = close if cp is None else cp
    cfg = BTConfig(
        top_k=tk, rebalance=rb, direction="long", min_names=mn, enforce_t_plus_1=False
    )
    return run_bt(cp, factor, config=cfg)


# ── Strategy factor panels (vectorized) ──


def panel_s4():
    """S4: F-Score top 20%."""
    f = FF["f_score"].copy()
    # rank each date, select top 20%
    return f.rank(axis=1, pct=True)


def panel_s5():
    """S5: 微盘 bottom 5% by circulating market cap."""
    # negative cmc as factor (large = small cap)
    return -cmc_p.rank(axis=1, pct=True).fillna(0)


def panel_s6():
    """S6: roa1>=median AND pb<median AND small cap → density."""
    roa1 = FF["roa1"]
    pb = pb_p
    mc = mc_p
    common = roa1.columns.intersection(pb.columns).intersection(mc.columns)
    common = common.intersection(close.columns)
    roa1 = roa1[common]
    pb = pb[common]
    mc = mc[common]
    # per date compute
    out = pd.DataFrame(0.0, index=roa1.index, columns=common)
    for dt in roa1.index:
        r = roa1.loc[dt].dropna()
        pv = pb.loc[dt].dropna()
        c = mc.loc[dt].dropna()
        both = r.index.intersection(pv.index).intersection(c.index)
        if len(both) < 100:
            continue
        med_r = r[both].median()
        r1 = both[r[both] >= med_r]
        if len(r1) < 1:
            continue
        r2 = r1[pv[r1] < pv[r1].median()]
        if len(r2) < 5:
            continue
        n = max(5, int(len(r2) * 0.1)) + 5
        top = c[r2].nsmallest(min(n, len(r2))).index
        out.loc[dt, top] = 1.0
    return out


def panel_s7():
    """S7: growth>=70%tile, yoy_eps>=median → small cap."""
    g = FF["growth"]
    ye = FF["yoy_eps"]
    mc = mc_p
    common = (
        g.columns.intersection(ye.columns)
        .intersection(mc.columns)
        .intersection(close.columns)
    )
    g = g[common]
    ye = ye[common]
    mc = mc[common]
    out = pd.DataFrame(0.0, index=g.index, columns=common)
    for dt in g.index:
        gv = g.loc[dt].dropna()
        yv = ye.loc[dt].dropna()
        cv = mc.loc[dt].dropna()
        both = gv.index.intersection(yv.index).intersection(cv.index)
        if len(both) < 100:
            continue
        cutoff = gv[both].quantile(0.7)
        gt = both[gv[both] >= cutoff]
        if len(gt) < 1:
            continue
        peg = gt[yv[gt] >= yv[gt].median()]
        if len(peg) < 3:
            continue
        top = cv[peg].nsmallest(max(4, min(15, len(peg)))).index
        out.loc[dt, top] = 1.0
    return out


def panel_s8():
    """S8: large cap, pe<20, pb<20 → score by 100/PE - PB."""
    pe = pe_p
    pb = pb_p
    mc = mc_p
    common = (
        pe.columns.intersection(pb.columns)
        .intersection(mc.columns)
        .intersection(close.columns)
    )
    pe = pe[common]
    pb = pb[common]
    mc = mc[common]
    out = pd.DataFrame(0.0, index=pe.index, columns=common)
    for dt in pe.index:
        pv = pe.loc[dt].dropna()
        bv = pb.loc[dt].dropna()
        cv = mc.loc[dt].dropna()
        both = pv.index.intersection(bv.index).intersection(cv.index)
        if len(both) < 50:
            continue
        large = cv.nlargest(max(50, int(len(cv.dropna()) * 0.2))).index.intersection(
            both
        )
        if len(large) < 5:
            continue
        pass1 = large[(pv[large] > 0) & (pv[large] < 20) & (bv[large] < 20)]
        if len(pass1) < 3:
            continue
        score = (100 / pv[pass1].clip(lower=0.01)) - bv[pass1]
        # top 5 names (not 100 for diversification)
        top = score.nlargest(min(5, len(score))).index
        out.loc[dt, top] = 1.0
    return out


def panel_s9():
    """S9: yoy_or_q>=15%, yoy_np_q>0, PEG<=1 → small cap."""
    npg = FF["yoy_np_q"]
    org = FF["yoy_or_q"]
    pe = pe_p
    mc = mc_p
    common = (
        npg.columns.intersection(org.columns)
        .intersection(pe.columns)
        .intersection(mc.columns)
        .intersection(close.columns)
    )
    npg = npg[common]
    org = org[common]
    pe = pe[common]
    mc = mc[common]
    out = pd.DataFrame(0.0, index=org.index, columns=common)
    for dt in org.index:
        n_ = npg.loc[dt].dropna()
        o_ = org.loc[dt].dropna()
        p_ = pe.loc[dt].dropna()
        c_ = mc.loc[dt].dropna()
        both = (
            n_.index.intersection(o_.index)
            .intersection(p_.index)
            .intersection(c_.index)
        )
        if len(both) < 100:
            continue
        rg = both[o_[both] >= 0.15]
        if len(rg) < 10:
            continue
        pg = rg[n_[rg] > 0]
        if len(pg) < 5:
            continue
        pv = p_[pg] / (n_[pg] * 100).clip(lower=0.01)
        ok = pg[pv <= 1.0]
        if len(ok) < 3:
            continue
        top = c_[ok].nsmallest(min(15, len(ok))).index
        out.loc[dt, top] = 1.0
    return out


def panel_s10():
    """S10: PE>0, PE<25, PB top100, growth top50."""
    pe = pe_p
    pb = pb_p
    g = FF["growth"]
    common = (
        pe.columns.intersection(pb.columns)
        .intersection(g.columns)
        .intersection(close.columns)
    )
    pe = pe[common]
    pb = pb[common]
    g = g[common]
    out = pd.DataFrame(0.0, index=pe.index, columns=common)
    for dt in pe.index:
        pv = pe.loc[dt].dropna()
        bv = pb.loc[dt].dropna()
        gv = g.loc[dt].dropna()
        both = pv.index.intersection(bv.index).intersection(gv.index)
        if len(both) < 200:
            continue
        r1 = both[(pv[both] > 0) & (pv[both] < 25)]
        if len(r1) < 100:
            continue
        r2 = bv[r1].nsmallest(100).index
        gr = gv[r2].dropna()
        r3 = gr.nlargest(50).index if len(gr) > 50 else r2[:50]
        out.loc[dt, r3] = 1.0
    return out


# ── Run all ──
R = {}

print("BL: EW", flush=True)
R["BL_EW"] = bt(
    pd.DataFrame(1.0, index=close.index, columns=close.columns), tk=9999, mn=1
)
print(f"  {R['BL_EW']}")

print("S1: skip", flush=True)
R["S1_ETF_Premium"] = {"error": "fund_nav only 2026"}

print("S2: ETF momentum", flush=True)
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
    R["S2_ETF_Momentum"] = bt(
        f2.rank(axis=1, pct=True).fillna(0), etf_close, tk=3, rb="monthly", mn=1
    )
except Exception as e:
    R["S2_ETF_Momentum"] = {"error": str(e)}
print(f"  {R['S2_ETF_Momentum']}")

print("S3: Index momentum", flush=True)
tgts = [c for c in ["000300.SH", "000905.SH", "399006.SZ"] if c in idx_close.columns]
try:
    c3 = idx_close[tgts]
    f3 = c3.pct_change(29).rank(axis=1, pct=True).fillna(0)
    R["S3_Index_Momentum"] = bt(f3, c3, tk=1, mn=1)
except Exception as e:
    R["S3_Index_Momentum"] = {"error": str(e)}
print(f"  {R['S3_Index_Momentum']}")

print("S4: F-Score", flush=True)
try:
    R["S4_FScore_RSRS"] = bt(panel_s4(), tk=30, rb="monthly")
except Exception as e:
    R["S4_FScore_RSRS"] = {"error": str(e)}
print(f"  {R['S4_FScore_RSRS']}")

print("S5: MicroCap", flush=True)
try:
    R["S5_MicroCap_Consistency"] = bt(panel_s5(), tk=10, rb="weekly")
except Exception as e:
    R["S5_MicroCap_Consistency"] = {"error": str(e)}
print(f"  {R['S5_MicroCap_Consistency']}")

print("S6: MultiFactor", flush=True)
try:
    R["S6_MultiFactor_Quantile"] = bt(panel_s6(), tk=10, rb="weekly")
except Exception as e:
    R["S6_MultiFactor_Quantile"] = {"error": str(e)}
print(f"  {R['S6_MultiFactor_Quantile']}")

print("S7: PEG Growth", flush=True)
try:
    R["S7_PEG_Growth"] = bt(panel_s7(), tk=4, rb="weekly")
except Exception as e:
    R["S7_PEG_Growth"] = {"error": str(e)}
print(f"  {R['S7_PEG_Growth']}")

print("S8: PB-POE", flush=True)
try:
    R["S8_PB_POE_MA"] = bt(panel_s8(), tk=5, rb="monthly")
except Exception as e:
    R["S8_PB_POE_MA"] = {"error": str(e)}
print(f"  {R['S8_PB_POE_MA']}")

print("S9: HighGrowth PEG", flush=True)
try:
    R["S9_HighGrowth_PEG"] = bt(panel_s9(), tk=10, rb="weekly")
except Exception as e:
    R["S9_HighGrowth_PEG"] = {"error": str(e)}
print(f"  {R['S9_HighGrowth_PEG']}")

print("S10: ThreeRound", flush=True)
try:
    R["S10_ThreeRound_Screen"] = bt(panel_s10(), tk=50, rb="weekly")
except Exception as e:
    R["S10_ThreeRound_Screen"] = {"error": str(e)}
print(f"  {R['S10_ThreeRound_Screen']}")

# ── Summary ──
print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)
rows = []
for n, r in R.items():
    if "error" in r:
        rows.append(
            {
                "Strategy": n,
                "AnnRet": "ERR",
                "Sharpe": "ERR",
                "MaxDD": "ERR",
                "TotRet": "ERR",
            }
        )
    else:
        rows.append(
            {
                "Strategy": n,
                "AnnRet": f"{r['ann']:+.2%}",
                "Sharpe": f"{r['sharpe']:.2f}",
                "MaxDD": f"{r['dd']:.2%}",
                "TotRet": f"{r['tot']:+.2%}",
            }
        )
print(pd.DataFrame(rows).to_string(index=False))

with open(str(OUT / "results.json"), "w") as f:
    json.dump(R, f, indent=2, default=str)
srcs = {
    "S2": "ETF量价",
    "S3": "指数量价",
    "S4": "consolidated f_score",
    "S5": "val cmc",
    "S6": "consolidated roa1+val pb/mc",
    "S7": "consolidated yoy_eps+growth",
    "S8": "val pe/pb/mc",
    "S9": "consolidated yoy_np_q+yoy_or_q",
    "S10": "consolidated growth+pe+pb",
}
with open(str(OUT / "report.md"), "w") as f:
    f.write(f"# 10 策略迁移回测结果\n\n区间: {START} ~ {END}\n\n")
    f.write("| 策略 | 年化 | 夏普 | 最大回撤 | 总收益 | 因子来源 |\n")
    f.write("|---|---:|---:|---:|---:|---|\n")
    for n, r in R.items():
        if "error" in r:
            f.write(f"| {n} | ❌ {r['error']} | — | — | — | — |\n")
        else:
            f.write(
                f"| {n} | {r['ann']:+.2%} | {r['sharpe']:.2f} | {r['dd']:.2%} | {r['tot']:+.2%} | {srcs.get(n[:2], '')} |\n"
            )
print(f"\nReport: {OUT / 'report.md'}")
