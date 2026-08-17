#!/usr/bin/env python3
"""Dedup Strategy Evaluation v8 — Realistic parameters + Robustness Checks"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "dedup_bt_v8"
V3_DIR = PROJECT_ROOT / "data_cache" / "factors" / "consolidated_v3" / "2026"
COST_TOTAL = 0.003  # 0.3% round-trip (0.15% commission + 0.15% slippage)
TOP_K = 20
START_DATE, END_DATE = "2026-01-05", "2026-06-30"

STRATEGIES = {
    "J_pos_ic_only": {
        "factors": ["cci_20", "reversal_10", "kurtosis_20", "kurtosis_60"],
        "weights": None,
        "desc": "Positive IC factors only",
    },
    "K_cross_cat_shrink": {
        "factors": [
            "cci_20",
            "davol_20",
            "garman_klass_vol_20",
            "close_open_ratio",
            "atr_6",
        ],
        "weights": None,
        "desc": "1 best per category (shrinkage)",
    },
    "M_spread_focus": {
        "factors": [
            "cci_20",
            "atr_6",
            "log_return_5",
            "high_low_ratio",
            "price_change_1",
        ],
        "weights": None,
        "desc": "Highest spread factors",
    },
    "N_positive_ir": {
        "factors": [
            "cci_20",
            "reversal_10",
            "kurtosis_20",
            "kurtosis_60",
            "high_low_ratio",
            "garman_klass_vol_20",
        ],
        "weights": None,
        "desc": "Best |IR| factors",
    },
    "O_combined_best": {
        "factors": [
            "cci_20",
            "reversal_10",
            "kurtosis_20",
            "log_return_5",
            "atr_6",
            "garman_klass_vol_20",
            "high_low_ratio",
            "close_open_ratio",
            "davol_20",
        ],
        "weights": None,
        "desc": "Combined best (expert pick)",
    },
    "P_ml_v2_shrink": {
        "factors": [
            "cci_20",
            "davol_20",
            "garman_klass_vol_20",
            "close_open_ratio",
            "atr_6",
        ],
        "weights": None,
        "desc": "ml/v2 per-category shrinkage",
    },
    "Q_all_20_equal": {
        "factors": [
            "log_return_5",
            "price_change_1",
            "reversal_10",
            "cci_20",
            "bbic",
            "davol_20",
            "force_index",
            "tvstd_6",
            "garman_klass_vol_20",
            "kurtosis_20",
            "kurtosis_60",
            "variance_120",
            "close_open_ratio",
            "high_low_ratio",
            "atr_6",
            "boll_pct_b",
            "boll_width",
            "rsi_14",
        ],
        "weights": None,
        "desc": "All 18 factors equal-weight",
    },
    "R_pos_plus_vol": {
        "factors": [
            "cci_20",
            "reversal_10",
            "kurtosis_20",
            "kurtosis_60",
            "davol_20",
            "atr_6",
        ],
        "weights": None,
        "desc": "Positive IC + top volume/tech",
    },
    "S_shrink_ic_weighted": {
        "factors": [
            "cci_20",
            "atr_6",
            "high_low_ratio",
            "close_open_ratio",
            "log_return_5",
            "davol_20",
        ],
        "weights": {
            "cci_20": 0.0345,
            "atr_6": -0.0356,
            "high_low_ratio": -0.0552,
            "close_open_ratio": -0.0352,
            "log_return_5": -0.0219,
            "davol_20": -0.01,
        },
        "desc": "Shrinkage + IC weights",
    },
    "T_cci_only": {
        "factors": ["cci_20"],
        "weights": None,
        "desc": "CCI 20 only (single factor)",
    },
}


def load_all_panels(strategy_factors):
    v3_files = sorted(V3_DIR.glob("factors_*.parquet"))
    all_dfs = []
    for pf in v3_files:
        schema = set(pq.read_schema(pf).names)
        avail = strategy_factors & schema
        if len(avail) < 2:
            continue
        cols = ["date", "symbol", *sorted(avail)]
        try:
            all_dfs.append(pd.read_parquet(pf, columns=cols))
        except:
            continue
    if not all_dfs:
        return {}
    full = pd.concat(all_dfs, ignore_index=True)
    full = full.dropna(subset=["symbol"])
    full["symbol"] = full["symbol"].str.upper()
    full["date"] = pd.to_datetime(full["date"])
    panels = {}
    for col in [c for c in full.columns if c not in ("date", "symbol")]:
        n_valid = full[col].notna().sum()
        if n_valid < len(full) * 0.01:
            continue
        panels[col] = full.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        )
    return panels


def compute_composite_dynamic(factor_panels, weights=None):
    valid = {k: v for k, v in factor_panels.items() if v is not None and not v.empty}
    if len(valid) < 2:
        return pd.DataFrame(), [0]
    all_dates = sorted(set.union(*[set(p.index) for p in valid.values()]))
    rows, cnts = {}, []
    for dt in all_dates:
        ranks, tw = [], 0.0
        for name, panel in valid.items():
            if dt not in panel.index:
                continue
            row = panel.loc[dt].dropna()
            if len(row) < 10:
                continue
            rank = row.rank(pct=True)
            w = weights.get(name, 1.0) if weights else 1.0
            if w < 0:
                rank = 1 - rank
                w = abs(w)
            ranks.append(rank * w)
            tw += w
        if len(ranks) < 2 or tw == 0:
            continue
        rows[dt] = sum(ranks) / tw
        cnts.append(len(ranks))
    if not rows:
        return pd.DataFrame(), [0]
    return pd.DataFrame(rows).T, cnts


def run_backtest(comp, close, top_k=TOP_K, cost=COST_TOTAL):
    if comp.empty or close.empty:
        return {"error": "empty"}
    cl = close.copy()
    cl.columns = [str(c).upper() for c in cl.columns]
    cd = sorted(set(comp.index) & set(cl.index))
    csym = sorted(set(comp.columns) & set(cl.columns))
    if not cd or not csym:
        return {"error": "no overlap"}
    comp = comp.loc[cd, csym]
    cl = cl.loc[cd, csym]
    rets = cl.pct_change(fill_method=None).shift(-1)
    daily, turnover, prev = [], [], set()
    for i in range(len(comp) - 1):
        row = comp.iloc[i].dropna()
        if len(row) < max(top_k, 5):
            continue
        picks = set(row.sort_values(ascending=False).index[:top_k])
        overlap = picks & set(rets.iloc[i].dropna().index)
        if len(overlap) < 5:
            continue
        gross = float(rets.iloc[i].loc[list(overlap)].mean())
        if prev:
            trades = len(picks ^ prev)
            net = gross - cost * (trades / len(picks))
            turnover.append(trades / len(picks))
        else:
            net = gross
        daily.append(net)
        prev = picks
    if not daily:
        return {"error": "no rets"}
    s = pd.Series(daily)
    n = len(s)
    tr = float(s.sum())
    ar = float((1 + tr) ** (252 / n) - 1)
    vol = float(s.std() * np.sqrt(252))
    shr = ar / vol if vol > 0 else 0
    eq = (1 + s).cumprod()
    cm = eq.cummax()
    dd = eq / cm - 1
    return {
        "n_dates": n,
        "ann_return_pct": round(ar * 100, 2),
        "sharpe_ratio": round(shr, 4),
        "max_dd_pct": round(float(dd.min()) * 100, 2),
        "win_rate": round(float((s > 0).mean()), 4),
        "avg_turnover": round(float(np.mean(turnover)), 4) if turnover else 0,
    }


def run_ic(comp, close):
    cl = close.copy()
    cl.columns = [str(c).upper() for c in cl.columns]
    cd = sorted(set(comp.index) & set(cl.index))
    csym = sorted(set(comp.columns) & set(cl.columns))
    if not cd or not csym:
        return {"error": "no overlap"}
    comp = comp.loc[cd, csym]
    cl = cl.loc[cd, csym]
    rets = cl.pct_change(fill_method=None).shift(-1)
    ics = []
    for i in range(len(comp) - 1):
        c = comp.iloc[i].dropna()
        r = rets.iloc[i].dropna()
        com = c.index.intersection(r.index)
        if len(com) < 30:
            continue
        icv = c[com].corr(r[com], method="spearman")
        if not np.isnan(icv):
            ics.append(icv)
    if len(ics) < 5:
        return {"error": f"few dates:{len(ics)}"}
    iser = pd.Series(ics)
    return {
        "n_dates": len(ics),
        "ic_mean": round(float(iser.mean()), 6),
        "ic_ir": round(float(iser.mean() / iser.std()), 6) if iser.std() > 0 else 0,
        "ic_pos_ratio": round(float((iser > 0).mean()), 6),
    }


def main():
    t0 = time.time()
    print("============================================================")
    print("  Dedup Strategy Evaluation v8 — Realistic Parameters")
    print(f"  Cost: {COST_TOTAL * 100:.1f}%/rt | Top-K: {TOP_K}")
    print(f"  Period: {START_DATE} ~ {END_DATE}")
    print("============================================================")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_f = set()
    [all_f.update(s["factors"]) for s in STRATEGIES.values()]
    print(f"\n[{len(all_f)} unique factors] Loading...")
    panels = load_all_panels(all_f)
    print(f"  Loaded {len(panels)}/{len(all_f)} factors")
    cache = FactorCache()
    close = cache.load_market_panel(START_DATE, END_DATE).get("close", pd.DataFrame())
    print(f"  Close: {close.shape[0]}d x {close.shape[1]} syms")
    print(f"\nRunning {len(STRATEGIES)} strategies...")
    results, ic_res, fcnt = {}, {}, {}
    for sname, sinfo in STRATEGIES.items():
        fcts = sinfo["factors"]
        wts = sinfo.get("weights")
        print(f"\n  [{sname}] {sinfo['desc']} ({len(fcts)} factors)")
        avail = {k: panels[k] for k in fcts if k in panels}
        nv = sum(1 for v in avail.values() if v is not None and not v.empty)
        if nv < 2:
            results[sname] = {"error": f"only {nv}/{len(fcts)}"}
            continue
        comp, fc = compute_composite_dynamic(avail, wts)
        fcnt[sname] = fc
        if comp.empty:
            results[sname] = {"error": "empty"}
            continue
        avg_n = sum(fc) / len(fc)
        nd = comp.shape[0]
        bt = run_backtest(comp, close)
        if "error" in bt:
            results[sname] = {"error": bt["error"]}
            continue
        results[sname] = bt
        print(
            f"  {bt['ann_return_pct']:+.2f}% SR={bt['sharpe_ratio']:.2f} MDD={bt['max_dd_pct']:.2f}% Win={bt['win_rate']:.0%} Turn={bt.get('avg_turnover', 0):.1%} N={bt['n_dates']}"
        )
        ic = run_ic(comp, close)
        if "error" not in ic:
            ic_res[sname] = ic
            print(
                f"  IC={ic['ic_mean']:+.4f} IR={ic['ic_ir']:.3f} Pos={ic['ic_pos_ratio']:.0%}"
            )

    # Rankings
    print("\n" + "=" * 60 + "\n  Backtest Ranking\n" + "=" * 60)
    ranked = [(n, r) for n, r in results.items() if "error" not in r]
    ranked.sort(key=lambda x: x[1].get("sharpe_ratio", -999), reverse=True)
    if ranked:
        h = f"  {'Rank':<4}{'Strategy':<20}{'AnnRet':>8}{'SR':>7}{'MDD':>7}{'Win':>5}{'Turn':>7}{'N':>5}"
        print(h)
        print("  " + "-" * len(h))
        for i, (n, r) in enumerate(ranked, 1):
            d = STRATEGIES[n]["desc"][:18]
            print(
                f"  {i:<4}{n:<20}{r.get('ann_return_pct', 0):>+7.2f}%{r.get('sharpe_ratio', 0):>7.2f}{r.get('max_dd_pct', 0):>6.2f}%{r.get('win_rate', 0):>4.0%}{r.get('avg_turnover', 0):>6.1%}{r.get('n_dates', 0):>5}  {d}"
            )

    if ic_res:
        print("\n" + "-" * 60 + "\n  IC Summary\n" + "-" * 60)
        icr = sorted(
            ic_res.items(), key=lambda x: abs(x[1].get("ic_ir", 0)), reverse=True
        )
        print(f"  {'Strategy':<20}{'IC_mean':>9}{'IR':>8}{'Pos%':>6}")
        for n, icv in icr:
            print(
                f"  {n:<20}{icv.get('ic_mean', 0):>+9.6f}{icv.get('ic_ir', 0):>8.4f}{icv.get('ic_pos_ratio', 0):>5.0%}"
            )

    # Save
    out = {
        "run_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
        "params": {
            "cost_round_trip": COST_TOTAL,
            "top_k": TOP_K,
            "period": f"{START_DATE}_{END_DATE}",
        },
        "strategies": {
            n: {"desc": s["desc"], "factors": s["factors"]}
            for n, s in STRATEGIES.items()
        },
        "strategy_ranking": [
            {"rank": i + 1, "name": n, **r} for i, (n, r) in enumerate(ranked)
        ],
        "backtest_results": results,
        "ic_results": ic_res,
    }
    with open(OUTPUT_DIR / "result.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUTPUT_DIR / 'result.json'} [{time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
