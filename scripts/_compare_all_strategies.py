#!/usr/bin/env python3
"""全量 129 策略统一口径对比。"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from analysis_v2.core import FactorCache
from analysis_v2.strategies.registry import ALL_STRATEGIES

START = "2023-01-01"
END = "2026-07-06"
TOP_K = 30
REBALANCE_DAYS = 20
COST_BP = 10
MIN_STOCKS = 200
OUT_DIR = PROJ / "data_cache/temp/research/unified_full_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 股票池推断
POOL_PAT = {
    k: re.compile(v, re.IGNORECASE)
    for k, v in {
        "csi1000": r"csi1000|zz1000|中证1000",
        "csi500": r"csi500|zz500|中证500",
        "hs300": r"hs300|沪深300|000300",
        "csi2000": r"csi2000|zz2000|中证2000",
        "small": r"small|小盘|微盘|micro",
        "etf": r"etf|ETF|折价|溢价|动量轮动",
        "broad_etf": r"宽基|RSRS",
    }.items()
}


def infer_pool(name, display=""):
    t = f"{name} {display}"
    for pool, pat in POOL_PAT.items():
        if pat.search(t):
            return pool
    return "all_a"


def top_k_backtest(composite, returns, direction="long"):
    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < 60:
        return {}
    daily = pd.Series(index=dates, dtype=float)
    pos, rc, ts = None, 0, 0.0
    cpb = COST_BP / 10000.0
    for i, dt in enumerate(dates):
        rb = i % REBALANCE_DAYS == 0
        if rb:
            fv = composite.loc[dt].dropna()
            if len(fv) < TOP_K:
                daily[dt] = np.nan
                continue
            np2 = set(
                fv.nlargest(TOP_K).index
                if direction == "long"
                else fv.nsmallest(TOP_K).index
            )
            if pos is not None:
                ts += len(np2.symmetric_difference(pos)) / 2 / TOP_K
            pos = np2
            rc += 1
        if pos is None or not pos:
            daily[dt] = np.nan
            continue
        rv = returns.loc[dt]
        h = [s for s in pos if s in rv.index and not np.isnan(rv[s])]
        if not h:
            daily[dt] = 0.0
            continue
        g = float(rv[h].mean())
        if rb and rc > 1:
            g -= 2 * cpb * (ts / max(rc - 1, 1))
        daily[dt] = g
    ret = daily.dropna()
    if len(ret) < 60:
        return {"ann_ret": None, "sharpe": None, "mdd": None, "n_days": len(ret)}
    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    std = float(ret.std())
    s = float(ret.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    cum = np.cumprod(1 + ret.values)
    p = np.maximum.accumulate(cum)
    return {
        "ann_ret": ann,
        "sharpe": s,
        "mdd": float(np.min((cum - p) / p)),
        "n_days": len(ret),
        "rebalances": rc,
        "avg_turnover": float(ts / max(rc - 1, 1)),
    }


def build_composite(panels, weights):
    dates = sorted(set.union(*[set(p.index) for p in panels.values()]))
    out = {}
    for dt in dates:
        w = None
        n = 0
        for fn, wt in weights.items():
            if fn not in panels or dt not in panels[fn].index:
                continue
            s = panels[fn].loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            r = s.rank(pct=True)
            if wt < 0:
                r = 1 - r
            w = r * abs(wt) if w is None else w + r * abs(wt)
            n += 1
        if w is None or n == 0:
            continue
        out[dt] = w / n
    if not out:
        return pd.DataFrame()
    asy = sorted(set.union(*[set(s.index) for s in out.values()]))
    df = pd.DataFrame(np.nan, index=sorted(out), columns=asy)
    for dt, s in out.items():
        df.loc[dt, s.index] = s.values
    return df


def main():
    t0 = time.time()
    print(
        f"Full Comparison — {START} ~ {END}  TopK={TOP_K} Rebal={REBALANCE_DAYS}d Cost={COST_BP}bp\n"
    )
    print(f"ALL_STRATEGIES: {len(ALL_STRATEGIES)}\n")

    cache = FactorCache()
    close = cache.load_market_panel(START, END)["close"]
    returns = close.pct_change().shift(-1).iloc[:-1]
    print(f"Returns: {returns.shape}\n")

    mk = returns.mean(axis=1).dropna()
    bm = {
        "strategy": "MarketEqualWeight",
        "display": "全市场等权基准",
        "family": "benchmark",
        "pool": "all_a",
        "sharpe": float(mk.mean() / mk.std() * np.sqrt(252)) if mk.std() > 0 else 0,
        "ann_ret": float(np.exp(np.log(1 + mk).sum() * 252 / len(mk)) - 1),
        "mdd": float(
            np.min(
                (
                    np.cumprod(1 + mk.values)
                    - np.maximum.accumulate(np.cumprod(1 + mk.values))
                )
                / np.maximum.accumulate(np.cumprod(1 + mk.values))
            )
        ),
        "n_days": len(mk),
        "n_factors": 0,
    }
    results = [bm]
    ran = 0
    skipped = 0
    excluded = {"P7_SizePremium", "P6v2_V5RiskControl"}

    for name, meta in sorted(ALL_STRATEGIES.items()):
        if name in excluded:
            continue
        weights = getattr(meta, "weights", {})
        if not weights:
            skipped += 1
            continue
        display = getattr(meta, "display", name)
        family = getattr(meta, "group", "?")
        pool = infer_pool(name, display)
        fn = getattr(meta, "factors_needed", list(weights.keys()))
        if any(f.startswith("__") for f in fn):
            results.append(
                {
                    "strategy": name,
                    "display": display,
                    "family": family,
                    "pool": pool,
                    "n_factors": len(weights),
                    "sharpe": None,
                    "ann_ret": None,
                    "mdd": None,
                    "n_days": 0,
                    "skip_reason": "非标因子(__)",
                }
            )
            skipped += 1
            continue
        panels = {}
        miss = []
        for f in weights:
            try:
                p = cache.get(f, START, END)
                if p is None or p.empty:
                    miss.append(f)
                    continue
                panels[f] = p.ffill(limit=90)
            except:
                miss.append(f)
                continue
        cov = len(panels) / max(len(weights), 1)
        if cov < 0.3 or not panels:
            results.append(
                {
                    "strategy": name,
                    "display": display,
                    "family": family,
                    "pool": pool,
                    "n_factors": len(panels),
                    "coverage": cov,
                    "sharpe": None,
                    "ann_ret": None,
                    "mdd": None,
                    "n_days": 0,
                    "skip_reason": f"因子不足 {len(panels)}/{len(weights)}",
                }
            )
            skipped += 1
            continue
        comp = build_composite(panels, weights)
        if comp.empty:
            results.append(
                {
                    "strategy": name,
                    "display": display,
                    "family": family,
                    "pool": pool,
                    "n_factors": len(panels),
                    "coverage": cov,
                    "sharpe": None,
                    "ann_ret": None,
                    "mdd": None,
                    "n_days": 0,
                    "skip_reason": "composite空",
                }
            )
            skipped += 1
            continue
        cd = sorted(comp.index.intersection(returns.index))
        cs = comp.columns.intersection(returns.columns)
        if len(cd) < 60 or len(cs) < 200:
            results.append(
                {
                    "strategy": name,
                    "display": display,
                    "family": family,
                    "pool": pool,
                    "n_factors": len(panels),
                    "coverage": cov,
                    "sharpe": None,
                    "ann_ret": None,
                    "mdd": None,
                    "n_days": len(cd),
                    "skip_reason": f"对齐太小 {len(cd)}d x {len(cs)}s",
                }
            )
            skipped += 1
            continue
        bt = top_k_backtest(comp.loc[cd, cs], returns.loc[cd, cs])
        results.append(
            {
                "strategy": name,
                "display": display,
                "family": family,
                "pool": pool,
                "n_factors": len(panels),
                "coverage": cov,
                **bt,
            }
        )
        ran += 1
        if bt.get("sharpe") is not None:
            print(
                f"  {name:40s} Sharpe={bt['sharpe']:+7.2f}  Ann={bt['ann_ret']:+7.1%}  MDD={bt['mdd']:+6.1%}  {pool:>8}  {family}",
                flush=True,
            )

    valid = [r for r in results if r.get("sharpe") is not None]
    null = [r for r in results if r.get("sharpe") is None]
    valid.sort(key=lambda x: -(x["sharpe"] or 0))
    sr = [results[0], *valid, *null]
    elapsed = time.time() - t0
    print(f"\n{'=' * 120}")
    print(
        f"{'Rank':<5} {'Strategy':<40} {'Sharpe':>7} {'AnnRet':>8} {'MDD':>7}  {'Pool':<10} {'Family':<12}"
    )
    print(f"{'=' * 120}")
    for i, r in enumerate(sr):
        if r.get("sharpe") is None:
            continue
        rk = "—" if i == 0 else str(i)
        print(
            f"{rk:<5} {r['strategy']:<40} {r['sharpe']:+7.2f} {r['ann_ret']:+7.1%} {r['mdd']:+6.1%}  {r.get('pool', ''):<10} {r.get('family', ''):<12}",
            flush=True,
        )
    print(f"\nRan: {ran}  Skipped: {skipped}")
    print(f"⏱️  {elapsed:.0f}s")

    lines = [
        f"# Full Strategy Comparison ({START} ~ {END})",
        f"TopK={TOP_K} | Rebal={REBALANCE_DAYS}d | Cost={COST_BP}bp | Long-only | Equal-weight | T+1",
        f"Total: {len(ALL_STRATEGIES)} | Ran: {ran} | Skipped: {skipped}\n",
        "| Rank | Strategy | Family | Factors | Pool | AnnReturn | **Sharpe** | MaxDD | Days |",
        "|:---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(sr):
        if r.get("sharpe") is None:
            ln = f"| — | {r['strategy']} | {r.get('family', '')} | {r.get('n_factors', '')} | {r.get('pool', '')} | N/A | N/A | N/A | — | *{r.get('skip_reason', '')}* |"
        else:
            rk = "—" if i == 0 else str(i)
            ln = f"| {rk} | **{r['strategy']}** | {r.get('family', '')} | {r.get('n_factors', '')} ({r.get('coverage', 1):.0%}) | {r.get('pool', '')} | {r['ann_ret']:+.2%} | **{r['sharpe']:+.2f}** | {r['mdd']:+.2%} | {r['n_days']} |"
        lines.append(ln)
    lines.append(f"\n*⏱️ {elapsed:.0f}s*")
    (OUT_DIR / "report.md").write_text("\n".join(lines))
    (OUT_DIR / "result.json").write_text(
        json.dumps(sr, ensure_ascii=False, indent=2, default=str)
    )
    print(f"\n✅ {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
