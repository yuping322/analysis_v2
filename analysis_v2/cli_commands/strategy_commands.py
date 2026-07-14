"""CLI: strategy — 多策略筛选器对比回测.

usage:
    analysis-v2 strategy list              # 列出所有可用筛选器
    analysis-v2 strategy run --name peg_growth --start 2020-01-02 --end 2025-12-31
    analysis-v2 strategy compare --all      # 跑全部筛选器并对比
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.run_context import (
    get_run_context,
    has_run_context,
)

from ._console import err, info, out

if TYPE_CHECKING:
    import argparse

# ── Config ──
START, END = "2020-01-02", "2025-12-31"
OUT_BASE = Path("data_cache") / "temp" / "strategy"


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("strategy", help="策略筛选器: 对比回测")
    sub = p.add_subparsers(dest="action", required=True)

    # list
    list_p = sub.add_parser("list", help="列出所有可用筛选器")
    list_p.set_defaults(func=_cmd_list)

    # run
    run_p = sub.add_parser("run", help="运行单个筛选器")
    run_p.add_argument(
        "--name",
        required=True,
        help="筛选器名（peg_growth / high_growth_peg / multi_factor_quantile / three_round / f_score）",
    )
    run_p.add_argument("--start", default=START)
    run_p.add_argument("--end", default=END)
    run_p.set_defaults(func=_cmd_run)

    # compare
    comp_p = sub.add_parser("compare", help="运行全部筛选器并对比")
    comp_p.add_argument("--start", default=START)
    comp_p.add_argument("--end", default=END)
    comp_p.add_argument("--all", action="store_true", help="包含全部10个策略")
    comp_p.set_defaults(func=_cmd_compare)


# ── Strategy definitions ──
SCREENER_DEFS = {
    "f_score": {
        "factors": ["f_score"],
        "rebalance": "monthly",
        "top_k": 500,
        "desc": "F-Score top 20%",
    },
    "peg_growth": {
        "factors": ["yoy_eps", "growth"],
        "valuation": ["market_cap"],
        "rebalance": "weekly",
        "top_k": 4,
        "desc": "PEG成长",
    },
    "multi_factor_quantile": {
        "factors": ["roa1"],
        "valuation": ["pb_ratio", "market_cap"],
        "rebalance": "weekly",
        "top_k": 15,
        "desc": "多因子分位",
    },
    "high_growth_peg": {
        "factors": ["yoy_np_q", "yoy_or_q"],
        "valuation": ["pe_ratio", "market_cap"],
        "rebalance": "weekly",
        "top_k": 15,
        "desc": "高增长 PEG",
    },
    "three_round": {
        "factors": ["growth"],
        "valuation": ["pe_ratio", "pb_ratio"],
        "rebalance": "weekly",
        "top_k": 50,
        "desc": "三轮筛选",
    },
}


# ── Data loaders ──
def _load_cons_factor(name):
    rows = []
    for ydir in sorted(Path("data_cache/factors/consolidated_v3").iterdir()):
        if not ydir.is_dir():
            continue
        y = int(ydir.name)
        if y < int(START[:4]) - 1:
            continue
        for fp in sorted(ydir.glob("*.parquet")):
            try:
                t = (
                    pq.ParquetFile(fp)
                    .read(columns=["symbol", "date", name])
                    .to_pandas()
                )
                t["date"] = pd.to_datetime(t["date"])
                rows.append(t)
            except:
                continue
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True).pivot_table(
        index="date", columns="symbol", values=name
    )
    df.columns = [c.upper() for c in df.columns]
    return df


def _load_val_panel(key):
    rows = []
    for p in sorted(
        Path("data_cache/market_data/daily/stock_valuation").glob("date=*/*.parquet")
    ):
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
    df = pd.concat(rows, ignore_index=True).pivot_table(
        index="_date", columns="symbol", values=key
    )
    df.columns = [c.upper() for c in df.columns]
    return df


# ── Screener functions ──
def _screen_fscore(pool, top_k):
    return pool["f_score"].rank(axis=1, pct=True)


def _screen_mfq(pool, top_k):
    roa1, pb, mc = pool["roa1"], pool["pb_ratio"], pool["market_cap"]
    common = roa1.columns.intersection(pb.columns).intersection(mc.columns)
    roa1, pb, mc = (d[common] for d in (roa1, pb, mc))
    out = pd.DataFrame(0.0, index=roa1.index, columns=common)
    for dt in roa1.index:
        r = roa1.loc[dt].dropna()
        p = pb.loc[dt].dropna()
        c = mc.loc[dt].dropna()
        both = r.index.intersection(p.index).intersection(c.index)
        if len(both) < 50:
            continue
        r1 = both[r[both] >= r[both].median()]
        if len(r1) < 5:
            continue
        r2 = r1[p[r1] < p[r1].median()]
        if len(r2) < 5:
            continue
        n = max(top_k, int(len(r2) * 0.1)) + 5
        top_c = c[r2].nsmallest(min(n, len(r2))).index
        out.loc[dt, list(top_c)] = 1.0
    return out


def _screen_peg(pool, top_k):
    g, ye, mc = pool["growth"], pool["yoy_eps"], pool["market_cap"]
    common = g.columns.intersection(ye.columns).intersection(mc.columns)
    g, ye, mc = (d[common] for d in (g, ye, mc))
    out = pd.DataFrame(0.0, index=g.index, columns=common)
    for dt in g.index:
        g0 = g.loc[dt].dropna()
        y0 = ye.loc[dt].dropna()
        m0 = mc.loc[dt].dropna()
        both = g0.index.intersection(y0.index).intersection(m0.index)
        if len(both) < 100:
            continue
        gt = both[g0[both] >= g0[both].quantile(0.7)]
        if len(gt) < 1:
            continue
        peg = gt[y0[gt] >= y0[gt].median()]
        if len(peg) < 3:
            continue
        top_c = m0[peg].nsmallest(max(top_k, min(15, len(peg)))).index
        out.loc[dt, list(top_c)] = 1.0
    return out


def _screen_high_growth(pool, top_k):
    npg, org, pe, mc = (
        pool["yoy_np_q"],
        pool["yoy_or_q"],
        pool["pe_ratio"],
        pool["market_cap"],
    )
    common = (
        npg.columns.intersection(org.columns)
        .intersection(pe.columns)
        .intersection(mc.columns)
    )
    npg, org, pe, mc = (d[common] for d in (npg, org, pe, mc))
    out = pd.DataFrame(0.0, index=npg.index, columns=common)
    for dt in npg.index:
        n = npg.loc[dt].dropna()
        o = org.loc[dt].dropna()
        p = pe.loc[dt].dropna()
        c = mc.loc[dt].dropna()
        both = n.index.intersection(o.index).intersection(p.index).intersection(c.index)
        if len(both) < 100:
            continue
        rg = both[o[both] >= 0.15]
        if len(rg) < 10:
            continue
        pg = rg[n[rg] > 0]
        if len(pg) < 5:
            continue
        pv = p[pg] / (n[pg] * 100).clip(lower=0.01)
        ok = pg[pv <= 1.0]
        if len(ok) < 3:
            continue
        top_c = c[ok].nsmallest(min(top_k + 5, len(ok))).index
        out.loc[dt, list(top_c)] = 1.0
    return out


def _screen_three_round(pool, top_k):
    pe, pb, g = pool["pe_ratio"], pool["pb_ratio"], pool["growth"]
    common = pe.columns.intersection(pb.columns).intersection(g.columns)
    pe, pb, g = (d[common] for d in (pe, pb, g))
    out = pd.DataFrame(0.0, index=pe.index, columns=common)
    for dt in pe.index:
        p = pe.loc[dt].dropna()
        b = pb.loc[dt].dropna()
        gg = g.loc[dt].dropna()
        both = p.index.intersection(b.index).intersection(gg.index)
        if len(both) < 200:
            continue
        r1 = both[(p[both] > 0) & (p[both] < 25)]
        if len(r1) < 100:
            continue
        r2 = b[r1].nsmallest(100).index
        gr = gg[r2].dropna()
        r3 = gr.nlargest(50).index if len(gr) > 50 else r2[:50]
        out.loc[dt, list(r3)] = 1.0
    return out


SCREENER_FNS = {
    "f_score": _screen_fscore,
    "multi_factor_quantile": _screen_mfq,
    "peg_growth": _screen_peg,
    "high_growth_peg": _screen_high_growth,
    "three_round": _screen_three_round,
}


# ── Backtest ──
@dataclass
class _C:
    top_k: int = 30
    rebalance: str = "weekly"
    commission: float = 0.0003
    slippage: float = 0.0005
    stamp_tax: float = 0.001


def _bt(close, factor, **kw):
    cfg = _C(top_k=kw.get("tk", 30), rebalance=kw.get("rb", "weekly"))
    f, c = _align(factor, close)
    if f.empty or c.empty:
        return {"ann": 0.0, "sharpe": 0.0, "dd": 0.0, "tot": 0.0}
    w = _weights(f, cfg)
    w = _rebal(w, cfg.rebalance).reindex(index=c.index, columns=c.columns).fillna(0.0)
    ret = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * ret).sum(axis=1)
    to = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = (
        gross
        - to * (cfg.commission + cfg.slippage)
        - cfg.stamp_tax * to.clip(lower=0.0) / 2.0
    )
    eq = 1e6 * (1.0 + net).cumprod()
    tr = float(eq.iloc[-1] / eq.iloc[0] - 1) if len(eq) > 1 else 0.0
    yrs = max(len(net) / 252.0, 1e-9)
    ar = float((1 + tr) ** (1 / yrs) - 1) if tr > -1 else -1.0
    sh = (
        float(net.mean() / net.std() * (252**0.5))
        if len(net) > 1 and net.std() > 1e-12
        else 0.0
    )
    dd = eq / eq.cummax() - 1.0
    wr = float((net > 0).mean()) if len(net) else 0.0
    return {
        "ann": ar,
        "sharpe": sh,
        "dd": float(dd.min()) if len(dd) else 0.0,
        "tot": tr,
        "wr": wr,
    }


def _align(f, c):
    f = f.copy()
    c = c.copy()
    f.columns = [x.upper() for x in f.columns]
    c.columns = [x.upper() for x in c.columns]
    i = f.index.intersection(c.index).sort_values()
    col = f.columns.intersection(c.columns)
    return f.loc[i, col].sort_index(), c.loc[i, col].sort_index()


def _weights(f, cfg):
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for d, row in f.iterrows():
        v = row.dropna()
        if len(v) < 5:
            continue
        k = min(cfg.top_k, len(v))
        sel = v.nlargest(k).index
        w.loc[d, sel] = min(1.0 / k, 0.1)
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


# ── Data load ──
def _load_all_data(start, end):
    cache = FactorCache()
    close = cache.load_market_panel(start, end)["close"]
    close.columns = [c.upper() for c in close.columns]
    pool = {}
    for name in ["f_score", "yoy_np_q", "yoy_or_q", "yoy_eps", "growth", "roa1"]:
        df = _load_cons_factor(name)
        if not df.empty:
            df = df.reindex(close.index, method="ffill")
            pool[name] = df
    for key in ["pe_ratio", "pb_ratio", "market_cap"]:
        df = _load_val_panel(key)
        if not df.empty:
            df = df.reindex(close.index, method="ffill")
            pool[key] = df
    return close, pool


# ── Commands ──
def _cmd_list(args):
    for name, meta in sorted(SCREENER_DEFS.items()):
        print(f"  {name:30s} {meta['desc']}")


def _cmd_run(args):
    name = args.name
    if name not in SCREENER_DEFS:
        err(f"Unknown screener: {name}")
        sys.exit(1)
    meta = SCREENER_DEFS[name]
    close, pool = _load_all_data(args.start, args.end)
    fp = SCREENER_FNS[name](pool, meta["top_k"])
    r = _bt(close, fp, tk=meta["top_k"], rb=meta["rebalance"])
    out(
        f"[{name}] ann={r['ann']:+.2%} sharpe={r['sharpe']:.2f} dd={r['dd']:.2%} tot={r['tot']:+.2%}"
    )


def _cmd_compare(args):
    close, pool = _load_all_data(args.start, args.end)
    results = {}
    for name, meta in sorted(SCREENER_DEFS.items()):
        info(f"Running {name}...")
        fp = SCREENER_FNS[name](pool, meta["top_k"])
        results[name] = _bt(close, fp, tk=meta["top_k"], rb=meta["rebalance"])
        out(
            f"  [{name}] ann={results[name]['ann']:+.2%} sharpe={results[name]['sharpe']:.2f} dd={results[name]['dd']:.2%}"
        )

    # Summary
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON")
    print("=" * 60)
    rows = []
    ref = results.get("multi_factor_quantile", {"ann": 0.1})
    for name, r in sorted(results.items()):
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r['ann']:+.2%}",
                "Sharpe": f"{r['sharpe']:.2f}",
                "MaxDD": f"{r['dd']:.2%}",
                "TotRet": f"{r['tot']:+.2%}",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    # Save if RunContext available
    if has_run_context():
        ctx = get_run_context()
        od = ctx.output_dir(OUT_BASE)
        (od / "result.json").write_text(json.dumps(results, indent=2))
        # Write manifest.json (3-file convention)
        (od / "manifest.json").write_text(
            json.dumps({
                "command": "strategy run",
                "exit_code": 0,
                "n_strategies": len(results),
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSaved: {od}")
