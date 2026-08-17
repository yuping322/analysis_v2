#!/usr/bin/env python3
"""统一口径对比所有策略 — 同一时期 / 同一成本 / 同一回测引擎 / 同一股票池."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

# ── 直接加载 production module, 绕过 broken strategies/__init__.py ──
_spec = importlib.util.spec_from_file_location(
    "analysis_v2.strategies.production",
    PROJ / "analysis_v2/strategies/production/__init__.py",
)
prod = importlib.util.module_from_spec(_spec)
# 伪造父包, 避免 hybrid import 时找不到
import types

parent = types.ModuleType("analysis_v2.strategies")
parent.__path__ = [str(PROJ / "analysis_v2/strategies")]
sys.modules["analysis_v2.strategies"] = parent
sys.modules["analysis_v2.strategies.production"] = prod
_spec.loader.exec_module(prod)

from analysis_v2.core import FactorCache

# ── 配置 ─────────────────────────────────────────────────────────
START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
REBALANCE_DAYS = 20
COST_BP = 3
MIN_STOCKS = 200

OUT_DIR = PROJ / "data_cache/temp/research/unified_strategy_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 排除: 仅基金/ETF 类策略（择时类不可直接与多头 TopK 对比）
EXCLUDE = {"P7_SizePremium", "C1_VolumeFilter", "C2_EnhancedRegime", "C4_RegimeFactor"}


def top_k_backtest(composite, returns, direction="long"):
    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < 60:
        return {
            "ann_ret": None,
            "sharpe": None,
            "mdd": None,
            "n_days": 0,
            "rebalances": 0,
            "avg_turnover": 0.0,
        }

    daily_ret = pd.Series(index=dates, dtype=float)
    pos = None
    rebal_cnt = 0
    turnover_sum = 0.0
    cpb = COST_BP / 10000.0

    for i, dt in enumerate(dates):
        is_rebal = i % REBALANCE_DAYS == 0
        if is_rebal:
            fv = composite.loc[dt].dropna()
            if len(fv) < TOP_K:
                daily_ret[dt] = np.nan
                continue
            new_pos = (
                set(fv.nlargest(TOP_K).index)
                if direction == "long"
                else set(fv.nsmallest(TOP_K).index)
            )
            if pos is not None:
                turnover_sum += len(new_pos.symmetric_difference(pos)) / 2 / TOP_K
            pos = new_pos
            rebal_cnt += 1

        if pos is None or len(pos) == 0:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt]
        holders = [s for s in pos if s in rv.index and not np.isnan(rv[s])]
        if len(holders) == 0:
            daily_ret[dt] = 0.0
            continue
        gross = float(rv[holders].mean())
        if is_rebal and rebal_cnt > 1:
            avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
            gross -= 2 * cpb * avg_turn
        daily_ret[dt] = gross

    ret = daily_ret.dropna()
    if len(ret) < 60:
        return {
            "ann_ret": None,
            "sharpe": None,
            "mdd": None,
            "n_days": len(ret),
            "rebalances": rebal_cnt,
            "avg_turnover": 0.0,
        }

    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": len(ret),
        "rebalances": rebal_cnt,
        "avg_turnover": float(turnover_sum / max(rebal_cnt - 1, 1)),
    }


def build_composite(factor_panels, weights):
    dates = sorted(set.union(*[set(p.index) for p in factor_panels.values()]))
    out = {}
    for dt in dates:
        weighted = None
        n = 0
        for fn, w in weights.items():
            if fn not in factor_panels or dt not in factor_panels[fn].index:
                continue
            s = factor_panels[fn].loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            r = s.rank(pct=True)
            if w < 0:
                r = 1 - r
            weighted = r * abs(w) if weighted is None else weighted + r * abs(w)
            n += 1
        if weighted is None or n == 0:
            continue
        out[dt] = weighted / n
    if not out:
        return pd.DataFrame()
    all_syms = sorted(set.union(*[set(s.index) for s in out.values()]))
    df = pd.DataFrame(np.nan, index=sorted(out.keys()), columns=all_syms)
    for dt, s in out.items():
        df.loc[dt, s.index] = s.values
    return df


def main():
    t0 = time.time()
    print(f"Unified Strategy Comparison — {START} ~ {END}", flush=True)
    print(f"TopK={TOP_K} Rebal={REBALANCE_DAYS}d Cost={COST_BP}bp\n", flush=True)

    cache = FactorCache()

    # 统一加载所有因子（策略共享）
    print("Loading market returns...", flush=True)
    close = cache.load_market_panel(START, END)["close"]
    returns = close.pct_change().shift(-1).iloc[:-1]
    print(f"  returns: {returns.shape}\n", flush=True)

    # 基准
    mk = returns.mean(axis=1).dropna()
    cum = np.cumprod(1 + mk.values)
    bm_mdd = float(
        np.min((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum))
    )
    bm_ret = float(np.exp(np.log(1 + mk).sum() * 252 / len(mk)) - 1)
    bm_sharpe = float(mk.mean() / mk.std() * np.sqrt(252)) if mk.std() > 0 else 0.0
    bm_sharpe

    results = [
        {
            "name": "MarketEqualWeight",
            "display": "全市场等权基准",
            "group": "benchmark",
            "ann_ret": bm_ret,
            "sharpe": bm_sharpe,
            "mdd": bm_mdd,
            "n_days": len(mk),
        }
    ]

    strat_list = [
        (n, m)
        for n, m in prod.PRODUCTION_STRATEGIES.items()
        if n not in EXCLUDE and m.weights and len(m.weights) > 0
    ]
    print(f"Strategies to evaluate: {len(strat_list)}\n", flush=True)

    blank = ["—", "—", "—", "—"]

    for name, meta in strat_list:
        weights = meta.weights
        panels = {}
        missing = []
        for fn in weights.keys():
            p = cache.get(fn, START, END)
            if p is None or p.empty:
                missing.append(fn)
                continue
            panels[fn] = p.ffill(limit=90)

        cov = len(panels) / max(len(weights), 1)
        if cov < 0.5 or len(panels) == 0:
            r = blank
            print(f"  {name:32s} SKIP coverage={cov:.0%}", flush=True)
            results.append(
                {
                    "name": name,
                    "display": meta.display,
                    "group": meta.group,
                    "n_factors": len(panels),
                    "coverage": cov,
                    "sharpe": None,
                    "ann_ret": None,
                    "mdd": None,
                }
            )
            continue

        comp = build_composite(panels, weights)
        if comp.empty:
            r = blank
            print(f"  {name:32s} SKIP empty composite", flush=True)
            results.append({**blank, "name": name, "display": meta.display})
            continue

        cd = sorted(comp.index.intersection(returns.index))
        cs = comp.columns.intersection(returns.columns)
        if len(cd) < 60 or len(cs) < 200:
            r = blank
            print(f"  {name:32s} SKIP {len(cd)}d x {len(cs)}s", flush=True)
            results.append({**blank, "name": name, "display": meta.display})
            continue

        bt = top_k_backtest(comp.loc[cd, cs], returns.loc[cd, cs])
        if bt["sharpe"] is None:
            print(
                f"  {name:32s}{meta.display[:30]:30s} bt failed n={bt['n_days']}d",
                flush=True,
            )
        else:
            print(
                f"  {name:32s}{meta.display[:30]:30s} Sharpe={bt['sharpe']:+7.2f}  "
                f"Ann={bt['ann_ret']:+7.1%}  MDD={bt['mdd']:+6.1%}  n={bt['n_days']}d",
                flush=True,
            )

        r = {
            "name": name,
            "display": meta.display,
            "group": meta.group,
            "n_factors": len(panels),
            "coverage": cov,
            **bt,
        }
        results.append(r)

    # 排序
    valid = [
        r
        for r in results[1:]
        if r.get("sharpe") is not None and r.get("ann_ret") is not None
    ]
    invalid = [
        r for r in results[1:] if r.get("sharpe") is None or r.get("ann_ret") is None
    ]
    valid.sort(key=lambda x: -(x["sharpe"] or 0))
    sorted_results = [results[0], *valid, *invalid]

    # 输出
    elapsed = time.time() - t0
    print(f"\n{'=' * 90}", flush=True)
    print(
        f"{'Rank':<5} {'Strategy':<32} {'Sharpe':>8} {'AnnRet':>9} {'MDD':>8}  {'n_days':>6}",
        flush=True,
    )
    print(f"{'=' * 90}", flush=True)
    for i, r in enumerate(sorted_results):
        if r.get("sharpe") is None or r.get("ann_ret") is None:
            print(f"  —   {r['name']:<32} {'N/A':>8} {'N/A':>9} {'N/A':>8}", flush=True)
            continue
        rank = "— " if r["name"] == "MarketEqualWeight" else f"{i:>2}"
        print(
            f"{rank:<5} {r['name']:<32} {r['sharpe']:+8.2f} {r['ann_ret']:+8.1%} {r['mdd']:+7.1%}  {r['n_days']:>6}",
            flush=True,
        )
    print(f"\n⏱️  {elapsed:.0f}s", flush=True)

    # 写文件
    lines = [
        f"# Unified Strategy Comparison  ({START} ~ {END})",
        f"TopK={TOP_K}  Rebalance={REBALANCE_DAYS}d  Cost={COST_BP}bp/side  Long-only  Equal-weight  T+1",
        f"Generated: {datetime.now().isoformat()}\n",
        "|Rank|Strategy|Group|#Factors|Coverage|AnnReturn|Sharpe|MaxDD|Days|Rebal|",
        "|---|---|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(sorted_results):
        if r.get("sharpe") is None or r.get("ann_ret") is None:
            lines.append(
                f"| — | {r['name']} | {r.get('group', '')} | "
                f"{r.get('n_factors', '-')} | — | N/A | N/A | N/A | — | — |"
            )
            continue
        rank = "—" if r["name"] == "MarketEqualWeight" else str(i)
        nf = r.get("n_factors", 0)
        cov = r.get("coverage", 0)
        lines.append(
            f"| {rank} | **{r['name']}** | {r.get('group', '')} | "
            f"{nf} | {cov:.0%} | "
            f"{r['ann_ret']:+.2%} | **{r['sharpe']:+.2f}** | {r['mdd']:+.2%} | "
            f"{r['n_days']} | {r.get('rebalances', 0)} |"
        )
    lines.append(f"\n---\n*⏱️ {elapsed:.0f}s*")

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT_DIR / "result.json").write_text(
        json.dumps(sorted_results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\n✅ {OUT_DIR / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
