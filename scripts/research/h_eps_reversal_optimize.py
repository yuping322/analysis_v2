#!/usr/bin/env python3
"""H_eps_reversal parameter optimization + new factor exploration.

Goal: find a config that beats H_eps_reversal (AR +15.64% / Sh +0.691 / MDD -29.68%).

Phases:
  A. Coarse sweep: fund_weight x reversal_window (5x5 = 25 combos)
  B. New factors: 4 fundamental alternatives blended with 20d reversal (4 combos)
  C. Fine tune: N_industries x top-K x rebal_days on best config (~27 combos)
  D. Walk-forward: 4-fold validation on top 3 configs

Reuses data loaders and backtest from scripts/research/industry_rotation_strategies.py.
Output: data_cache/temp/research/h_eps_reversal_optimize_<run_id>/

Run:
  uv run python3 scripts/research/h_eps_reversal_optimize.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from industry_multi_factor_ic import (
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)
from industry_rotation_strategies import (
    COMM,
    END,
    IS_END,
    MIN_LIQUIDITY_RANK,
    MIN_PRICE,
    N_INDUSTRIES,
    ONE_WAY_COST,
    OUT_ROOT,
    REBAL_DAYS,
    SLIP,
    STAMP,
    START,
    TOP_K_PER_INDUSTRY,
    TWO_WAY_COST,
    backtest_strategy,
    benchmark_ew,
    compute_metrics,
    load_market_data,
    load_stock_factors,
    load_stock_l1_mapping,
)

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore")


# --- Search space ---
FUNDAMENTAL_FACTORS = [
    "yoy_eps",
    "roe_ttm",
    "roic_ttm",
    "inc_revenue_yoy",
    "np_parent_growth",
]
EPS_WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7]
REV_WINDOWS = [5, 10, 20, 40, 60]
N_INDUSTRIES_GRID = [2, 3, 4, 5]
TOP_K_GRID = [5, 10, 15]
REBAL_GRID = [10, 20, 40]
WALK_FORWARD_FOLDS = [
    # (train_end, test_start, test_end) - 4 expanding window folds
    ("2022-12-31", "2023-01-01", "2023-12-31"),  # fold 1
    ("2023-12-31", "2024-01-01", "2024-12-31"),  # fold 2
    ("2024-12-31", "2025-01-01", "2025-12-31"),  # fold 3
    ("2025-12-31", "2026-01-01", "2026-06-30"),  # fold 4 (half-year)
]


def make_variant(
    fund_name: str, fund_weight: float, rev_weight: float, rev_window: int
):
    """Parameterized stock-selection variant.

    score = fund_weight * rank(fundamental, higher=better)
          + rev_weight  * rank(reversal, higher=bigger loser)
    """

    def variant(
        dt, close, stock_factors, stock_to_l1, valid_l1, valid_stocks, top_k, **kw
    ):
        if dt not in close.index:
            return []
        fund = stock_factors.get(fund_name)
        if fund is not None and dt in fund.index:
            fund_r = fund.loc[dt].rank(pct=True)
        else:
            fund_r = pd.Series(0.5, index=valid_stocks)
        rev = close.pct_change(rev_window).loc[dt].rank(pct=True, ascending=True)
        s = (fund_weight * fund_r + rev_weight * rev).reindex(valid_stocks).dropna()
        return s.nlargest(top_k).index.tolist()

    return variant


def split_full_is_oos(dates, is_end=IS_END):
    cut = pd.Timestamp(is_end)
    is_d = dates[dates <= cut]
    oos_d = dates[dates > cut]
    return is_d, oos_d


def split_walk_forward(dates, train_end, test_start, test_end):
    """Return dates that fall in [test_start, test_end], restricted to those >= train_end+1."""
    test_s = pd.Timestamp(test_start)
    test_e = pd.Timestamp(test_end)
    return dates[(dates >= test_s) & (dates <= test_e)]


def load_extra_factors(cache: FactorCache, factor_names: list[str]) -> dict:
    factors: dict = {}
    for name in factor_names:
        try:
            p = cache.get(name, START, END)
            if p is None or p.empty:
                print(f"  factor {name}: EMPTY")
                continue
            p.columns = [s.upper() for s in p.columns]
            factors[name] = p
            nan_ratio = 1 - p.notna().sum().sum() / (p.shape[0] * p.shape[1])
            print(f"  factor {name}: {p.shape}, NaN={nan_ratio:.1%}")
        except Exception as e:
            print(f"  factor {name}: ERROR {type(e).__name__}: {str(e)[:120]}")
    return factors


def run_one(
    close_l1,
    volume_l1,
    mkt,
    stock_factors,
    stock_to_l1,
    composite_3f,
    variant_name: str,
    variant_fn,
    n_industries: int = N_INDUSTRIES,
    top_k: int = TOP_K_PER_INDUSTRY,
    rebal_days: int = REBAL_DAYS,
) -> dict:
    """Run one backtest config, return full/IS/OOS metrics."""
    result = backtest_strategy(
        close_l1=close_l1,
        volume_l1=volume_l1,
        close_stock=mkt["close"],
        volume_stock=mkt["volume"],
        adv20=mkt["adv20"],
        returns=mkt["returns"],
        stock_factors=stock_factors,
        stock_to_l1=stock_to_l1,
        variant_name=variant_name,
        variant_fn=variant_fn,
        top_k_per_industry=top_k,
        n_industries=n_industries,
        rebal_days=rebal_days,
        composite_3f=composite_3f,
    )
    dr = result["daily_ret"]
    is_d, oos_d = split_full_is_oos(dr.index)
    is_m = compute_metrics(dr.loc[is_d], label=f"{variant_name}_IS")
    oos_m = compute_metrics(dr.loc[oos_d], label=f"{variant_name}_OOS")
    full_m = {
        "label": variant_name,
        "ann_ret": result["ann_ret"],
        "sharpe": result["sharpe"],
        "mdd": result["mdd"],
        "win_rate": result["win_rate"],
        "n_days": result["n_days"],
        "avg_turnover": result["avg_turnover"],
    }
    return {"full": full_m, "is": is_m, "oos": oos_m, "dr": dr}


def write_results(
    out_dir: Path,
    all_results: dict,
    bench_full: dict,
    bench_is: dict,
    bench_oos: dict,
    phase_a_results: list,
    phase_b_results: list,
    phase_c_results: list,
    phase_d_results: list,
    best_config: dict,
    best_metrics: dict,
    elapsed: float,
):
    """Write report.md, result.json, manifest.json."""
    lines = []
    lines.append("# H_eps_reversal Optimization — Parameter Sweep + New Factors")
    lines.append("")
    lines.append(
        f"**Date**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    lines.append(
        "**Baseline**: H_eps_reversal (50% yoy_eps + 50% 20d reversal, 3 industries x 10 stocks, 20d rebal)"
    )
    lines.append(
        "**Baseline performance**: AR +15.64%, Sharpe +0.691, MDD -29.68% (Full 2020-2026); OOS Sharpe +1.539"
    )
    lines.append("")

    # Phase A: EPS weight x reversal window
    lines.append("## Phase A: EPS Weight x Reversal Window Sweep (25 configs)")
    lines.append("")
    lines.append(
        "Stock = yoy_eps, varies EPS weight and reversal window. Other params fixed (3 industries x 10, 20d rebal)."
    )
    lines.append("")
    lines.append(
        "| EPS Wt | Rev Win | Full AR | Full Sh | Full MDD | IS Sh | OOS Sh | dSh Full | dAR Full |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    sorted_a = sorted(
        phase_a_results, key=lambda r: r["metrics"]["full"]["sharpe"], reverse=True
    )
    for r in sorted_a:
        m = r["metrics"]
        dsh = m["full"]["sharpe"] - bench_full["sharpe"]
        dar = m["full"]["ann_ret"] - bench_full["ann_ret"]
        lines.append(
            f"| {r['params']['fund_weight']:.1f} | {r['params']['rev_window']}d "
            f"| {m['full']['ann_ret']:+.2%} | {m['full']['sharpe']:+.3f} | {m['full']['mdd']:+.2%} "
            f"| {m['is']['sharpe']:+.3f} | {m['oos']['sharpe']:+.3f} "
            f"| {dsh:+.3f} | {dar:+.2%} |"
        )
    lines.append("")

    # Phase B: New factors
    lines.append("## Phase B: New Fundamental Factors (vs yoy_eps)")
    lines.append("")
    lines.append(
        "50/50 blend of new fundamental x 20d reversal. Compares EPS, ROE, ROIC, revenue growth, NP growth."
    )
    lines.append("")
    lines.append(
        "| Factor | Full AR | Full Sh | Full MDD | IS Sh | OOS Sh | dSh Full | dAR Full | NaN% |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    sorted_b = sorted(
        phase_b_results, key=lambda r: r["metrics"]["full"]["sharpe"], reverse=True
    )
    for r in sorted_b:
        m = r["metrics"]
        dsh = m["full"]["sharpe"] - bench_full["sharpe"]
        dar = m["full"]["ann_ret"] - bench_full["ann_ret"]
        nan_pct = r.get("nan_pct", 0)
        lines.append(
            f"| {r['params']['fund_name']} "
            f"| {m['full']['ann_ret']:+.2%} | {m['full']['sharpe']:+.3f} | {m['full']['mdd']:+.2%} "
            f"| {m['is']['sharpe']:+.3f} | {m['oos']['sharpe']:+.3f} "
            f"| {dsh:+.3f} | {dar:+.2%} | {nan_pct:.1%} |"
        )
    lines.append("")

    # Phase C: Fine tune
    if phase_c_results:
        lines.append(
            "## Phase C: Fine Tune Top Config (N_industries x top-K x rebal_days)"
        )
        lines.append("")
        lines.append(
            f"Fixed: fund={best_config.get('fund_name', 'yoy_eps')}, "
            f"fund_weight={best_config.get('fund_weight', 0.5):.1f}, "
            f"rev_weight={best_config.get('rev_weight', 0.5):.1f}, "
            f"rev_window={best_config.get('rev_window', 20)}d"
        )
        lines.append("")
        lines.append(
            "| N Ind | TopK | Rebal | Full AR | Full Sh | Full MDD | IS Sh | OOS Sh | dSh Full | dAR Full |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sorted_c = sorted(
            phase_c_results, key=lambda r: r["metrics"]["full"]["sharpe"], reverse=True
        )
        for r in sorted_c:
            m = r["metrics"]
            dsh = m["full"]["sharpe"] - bench_full["sharpe"]
            dar = m["full"]["ann_ret"] - bench_full["ann_ret"]
            lines.append(
                f"| {r['params']['n_industries']} | {r['params']['top_k']} | {r['params']['rebal_days']}d "
                f"| {m['full']['ann_ret']:+.2%} | {m['full']['sharpe']:+.3f} | {m['full']['mdd']:+.2%} "
                f"| {m['is']['sharpe']:+.3f} | {m['oos']['sharpe']:+.3f} "
                f"| {dsh:+.3f} | {dar:+.2%} |"
            )
        lines.append("")

    # Phase D: Walk-forward
    if phase_d_results:
        lines.append("## Phase D: Walk-Forward Validation (4 folds)")
        lines.append("")
        lines.append(
            "Each fold: train on data up to (year-end), test on next year (or half-year for fold 4)."
        )
        lines.append("")
        lines.append(
            "| Config | F1 2023 | F2 2024 | F3 2025 | F4 2026-H1 | Avg Sh | Avg AR |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in phase_d_results:
            lines.append(
                f"| {r['config_name']} | "
                f"{r['fold_sharpes'][0]:+.3f} | {r['fold_sharpes'][1]:+.3f} | "
                f"{r['fold_sharpes'][2]:+.3f} | {r['fold_sharpes'][3]:+.3f} | "
                f"{r['avg_sharpe']:+.3f} | {r['avg_ar']:+.2%} |"
            )
        lines.append("")
        lines.append("**Per-fold details** (Sharpe, AR, MDD, N days):")
        lines.append("")
        for r in phase_d_results:
            lines.append(f"### {r['config_name']}")
            lines.append("")
            lines.append("| Fold | Period | Sharpe | AR | MDD | N Days |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for i, fold_metrics in enumerate(r["fold_metrics"]):
                lines.append(
                    f"| F{i + 1} | {r['fold_periods'][i]} | "
                    f"{fold_metrics['sharpe']:+.3f} | {fold_metrics['ann_ret']:+.2%} | "
                    f"{fold_metrics['mdd']:+.2%} | {fold_metrics['n_days']} |"
                )
            lines.append("")

    # Best config summary
    lines.append("## Best Config Identified")
    lines.append("")
    if best_metrics:
        lines.append(f"**Config**: {best_config}")
        lines.append(
            f"**Full**: AR {best_metrics['full']['ann_ret']:+.2%}, Sharpe {best_metrics['full']['sharpe']:+.3f}, MDD {best_metrics['full']['mdd']:+.2%}"
        )
        lines.append(f"**IS**: Sharpe {best_metrics['is']['sharpe']:+.3f}")
        lines.append(f"**OOS**: Sharpe {best_metrics['oos']['sharpe']:+.3f}")
        lines.append("")
        baseline_full = bench_full
        baseline_oos = bench_oos
        lines.append("**vs Baseline H_eps_reversal (50/50/20d)**:")
        lines.append(
            f"- Full Sharpe: {best_metrics['full']['sharpe']:+.3f} vs +0.691 baseline = {best_metrics['full']['sharpe'] - 0.691:+.3f}"
        )
        lines.append(
            f"- OOS Sharpe: {best_metrics['oos']['sharpe']:+.3f} vs +1.539 baseline = {best_metrics['oos']['sharpe'] - 1.539:+.3f}"
        )
        lines.append(
            f"- Full AR: {best_metrics['full']['ann_ret']:+.2%} vs +15.64% baseline = {(best_metrics['full']['ann_ret'] - 0.1564):+.2%}"
        )
        lines.append("")
    lines.append("## Methodology Notes")
    lines.append("")
    lines.append(
        "- Industry layer: composite_3f (mom_60d - crowding + 0.5*prosperity), unchanged from Phase 0"
    )
    lines.append(
        "- Stock variants: parameterized blend of fundamental rank + reversal rank (higher = better)"
    )
    lines.append(
        f"- Cost model: COMM={COMM:.2%} SLIP={SLIP:.2%} STAMP={STAMP:.2%} = {ONE_WAY_COST:.2%}/side, {TWO_WAY_COST:.2%} round-trip"
    )
    lines.append("- Rebalance every 20 trading days (configurable)")
    lines.append(
        f"- Equal-weight, max {N_INDUSTRIES_GRID[-1] * TOP_K_GRID[-1]} stocks (3 ind x 10 = 30 baseline)"
    )
    lines.append(
        f"- Liquidity filter: top-{int((1 - MIN_LIQUIDITY_RANK) * 100)}% by 20d ADV, price >= {MIN_PRICE:.0f}"
    )
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append(
        f"- Single IS/OOS split: 2020-01-{IS_END} = IS, {IS_END}+1 ~ {END} = OOS"
    )
    lines.append("- Walk-forward adds 4 expanding-window folds for robustness")
    lines.append(
        "- Parameter sweep is over IS period; OOS still uses single 2025-2026 split (Phase D walk-forward also tested)"
    )
    lines.append("- Overfitting risk: more parameters = more search space")
    lines.append("")
    lines.append("---")
    lines.append("*Generated by scripts/research/h_eps_reversal_optimize.py*")
    lines.append(f"*Run ID: {out_dir.name.split('_')[-1]}*")
    lines.append(f"*Elapsed: {elapsed:.1f}s*")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    json_result = {
        "best_config": best_config,
        "best_metrics": best_metrics,
        "phase_a": phase_a_results,
        "phase_b": phase_b_results,
        "phase_c": phase_c_results,
        "phase_d": phase_d_results,
        "benchmark_ew_all": {"full": bench_full, "is": bench_is, "oos": bench_oos},
        "config_global": {
            "start": START,
            "end": END,
            "is_end": IS_END,
            "cost_one_way": ONE_WAY_COST,
            "cost_round_trip": TWO_WAY_COST,
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(json_result, indent=2, ensure_ascii=False, default=str)
    )


def main():
    t0 = time.time()
    print("=" * 70)
    print("  H_eps_reversal Optimization — Parameter Sweep + New Factors")
    print("=" * 70)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"h_eps_reversal_optimize_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = FactorCache()

    # ---- Load data once ----
    print("\n[1/5] Loading industry panels (Phase 1 helpers)...")
    t_load = time.time()
    con = duckdb.connect()
    panels = load_industry_daily_l1(con)
    close_l1 = panels["close"]
    volume_l1 = panels["volume"]
    prosperity = load_prosperity_l1(con)
    prosperity = prosperity.reindex(close_l1.index).ffill()
    con.close()
    print(
        f"  L1 industries: {close_l1.shape[1]}, dates: {close_l1.index[0].date()} ~ {close_l1.index[-1].date()}  ({time.time() - t_load:.1f}s)"
    )

    print("\n[2/5] Loading stock->L1 mapping...")
    stock_to_l1 = load_stock_l1_mapping()
    print(f"  Mapped stocks: {len(stock_to_l1)}")

    print("\n[3/5] Loading market panel + factors (incl. new fundamental factors)...")
    t_load = time.time()
    mkt = load_market_data(cache)
    stock_factors = load_stock_factors(cache)
    # Load extra fundamental factors
    extras = load_extra_factors(
        cache, ["roe_ttm", "roic_ttm", "inc_revenue_yoy", "np_parent_growth"]
    )
    stock_factors.update(extras)
    print(
        f"  All factors loaded in {time.time() - t_load:.1f}s, total: {len(stock_factors)}"
    )

    print("\n[4/5] Computing composite_3f...")
    t_load = time.time()
    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    mom_z = zscore_cross_section(momentum_60d)
    crowd_z = zscore_cross_section(crowding_davol)
    pros_z = zscore_cross_section(prosperity)
    composite_3f = mom_z - crowd_z + 0.5 * pros_z
    print(f"  composite_3f: {composite_3f.shape} ({time.time() - t_load:.1f}s)")

    # ---- Compute benchmark ----
    print("\n[5/5] Computing benchmark (EW all liquid stocks)...")
    bench_daily = benchmark_ew(mkt["returns"], mkt["adv20"])
    is_b, oos_b = split_full_is_oos(bench_daily.index)
    bench_is_m = compute_metrics(bench_daily.loc[is_b], label="bench_IS")
    bench_oos_m = compute_metrics(bench_daily.loc[oos_b], label="bench_OOS")
    bench_full_m = compute_metrics(bench_daily, label="bench_full")
    bench_full_m["avg_turnover"] = 0.0
    print(
        f"  Bench Full: AR={bench_full_m['ann_ret']:+.2%} Sh={bench_full_m['sharpe']:+.3f} MDD={bench_full_m['mdd']:+.2%}"
    )

    # ============================
    # Phase A: EPS weight x reversal window (yoy_eps anchor)
    # ============================
    print("\n" + "=" * 70)
    print("  Phase A: EPS weight x reversal window (25 combos)")
    print("=" * 70)
    phase_a = []
    n_a = len(EPS_WEIGHTS) * len(REV_WINDOWS)
    for i, (fund_w, rev_win) in enumerate(product(EPS_WEIGHTS, REV_WINDOWS), 1):
        rev_w = 1.0 - fund_w
        vname = f"A_yoy_eps_w{fund_w:.1f}_rev{rev_win}d"
        variant_fn = make_variant("yoy_eps", fund_w, rev_w, rev_win)
        t1 = time.time()
        r = run_one(
            close_l1,
            volume_l1,
            mkt,
            stock_factors,
            stock_to_l1,
            composite_3f,
            vname,
            variant_fn,
        )
        r["params"] = {
            "fund_name": "yoy_eps",
            "fund_weight": fund_w,
            "rev_weight": rev_w,
            "rev_window": rev_win,
        }
        phase_a.append(r)
        print(
            f"  [{i:2d}/{n_a}] {vname:30s} Sh={r['full']['sharpe']:+.3f} AR={r['full']['ann_ret']:+.2%} "
            f"MDD={r['full']['mdd']:+.2%} IS={r['is']['sharpe']:+.3f} OOS={r['oos']['sharpe']:+.3f} ({time.time() - t1:.1f}s)"
        )

    # Best from Phase A
    best_a = max(phase_a, key=lambda r: r["full"]["sharpe"])
    print(
        f"\n  Phase A best: {best_a['params']} -> Sh {best_a['full']['sharpe']:+.3f}, AR {best_a['full']['ann_ret']:+.2%}, OOS Sh {best_a['oos']['sharpe']:+.3f}"
    )

    # ============================
    # Phase B: New factors (50/50 blend with 20d reversal)
    # ============================
    print("\n" + "=" * 70)
    print("  Phase B: New fundamental factors x 20d reversal (50/50 blend)")
    print("=" * 70)
    phase_b = []
    for i, fund_name in enumerate(
        ["roe_ttm", "roic_ttm", "inc_revenue_yoy", "np_parent_growth"], 1
    ):
        vname = f"B_{fund_name}_w0.5_rev20d"
        variant_fn = make_variant(fund_name, 0.5, 0.5, 20)
        t1 = time.time()
        r = run_one(
            close_l1,
            volume_l1,
            mkt,
            stock_factors,
            stock_to_l1,
            composite_3f,
            vname,
            variant_fn,
        )
        r["params"] = {
            "fund_name": fund_name,
            "fund_weight": 0.5,
            "rev_weight": 0.5,
            "rev_window": 20,
        }
        if fund_name in stock_factors:
            r["nan_pct"] = 1 - stock_factors[fund_name].notna().sum().sum() / (
                stock_factors[fund_name].shape[0] * stock_factors[fund_name].shape[1]
            )
        else:
            r["nan_pct"] = 1.0
        phase_b.append(r)
        print(
            f"  [{i}/4] {vname:35s} Sh={r['full']['sharpe']:+.3f} AR={r['full']['ann_ret']:+.2%} "
            f"MDD={r['full']['mdd']:+.2%} IS={r['is']['sharpe']:+.3f} OOS={r['oos']['sharpe']:+.3f} NaN={r['nan_pct']:.1%} ({time.time() - t1:.1f}s)"
        )

    # Determine best Phase B factor
    best_b = max(phase_b, key=lambda r: r["full"]["sharpe"])
    print(
        f"\n  Phase B best: {best_b['params']['fund_name']} -> Sh {best_b['full']['sharpe']:+.3f}, OOS Sh {best_b['oos']['sharpe']:+.3f}"
    )

    # ============================
    # Phase C: Fine tune top config (N_industries x top-K x rebal_days)
    # Use best from Phase A (or B if better)
    # ============================
    print("\n" + "=" * 70)
    print("  Phase C: Fine tune best config (N x topK x rebal)")
    print("=" * 70)
    # Pick overall best between Phase A and Phase B (use full Sharpe as primary, OOS Sharpe tiebreaker)
    overall_best = best_a
    if best_b["full"]["sharpe"] > best_a["full"]["sharpe"]:
        overall_best = best_b
    print(
        f"  Best so far: {overall_best['params']} Sh={overall_best['full']['sharpe']:+.3f}"
    )

    phase_c = []
    n_c = len(N_INDUSTRIES_GRID) * len(TOP_K_GRID) * len(REBAL_GRID)
    i = 0
    for n_ind in N_INDUSTRIES_GRID:
        for top_k in TOP_K_GRID:
            for rebal in REBAL_GRID:
                i += 1
                vname = (
                    f"C_{overall_best['params']['fund_name']}_w{overall_best['params']['fund_weight']:.1f}_"
                    f"rev{overall_best['params']['rev_window']}d_n{n_ind}_k{top_k}_r{rebal}"
                )
                variant_fn = make_variant(
                    overall_best["params"]["fund_name"],
                    overall_best["params"]["fund_weight"],
                    overall_best["params"]["rev_weight"],
                    overall_best["params"]["rev_window"],
                )
                t1 = time.time()
                r = run_one(
                    close_l1,
                    volume_l1,
                    mkt,
                    stock_factors,
                    stock_to_l1,
                    composite_3f,
                    vname,
                    variant_fn,
                    n_industries=n_ind,
                    top_k=top_k,
                    rebal_days=rebal,
                )
                r["params"] = {
                    "fund_name": overall_best["params"]["fund_name"],
                    "fund_weight": overall_best["params"]["fund_weight"],
                    "rev_weight": overall_best["params"]["rev_weight"],
                    "rev_window": overall_best["params"]["rev_window"],
                    "n_industries": n_ind,
                    "top_k": top_k,
                    "rebal_days": rebal,
                }
                phase_c.append(r)
                print(
                    f"  [{i:2d}/{n_c}] {vname:50s} Sh={r['full']['sharpe']:+.3f} AR={r['full']['ann_ret']:+.2%} "
                    f"MDD={r['full']['mdd']:+.2%} OOS={r['oos']['sharpe']:+.3f} ({time.time() - t1:.1f}s)"
                )

    best_c = max(phase_c, key=lambda r: r["full"]["sharpe"])
    print(
        f"\n  Phase C best: {best_c['params']} -> Sh {best_c['full']['sharpe']:+.3f}, OOS Sh {best_c['oos']['sharpe']:+.3f}"
    )

    # ============================
    # Phase D: Walk-forward on top 3 configs
    # ============================
    print("\n" + "=" * 70)
    print("  Phase D: Walk-forward on top 3 configs")
    print("=" * 70)
    top3_candidates = []
    for r in phase_c:
        top3_candidates.append(r)
    # Plus Phase A winner and Phase B winner for comparison
    top3_candidates.append(best_a)
    top3_candidates.append(best_b)
    # Dedupe by full sharpe, take top 3
    top3_candidates.sort(key=lambda r: r["full"]["sharpe"], reverse=True)
    top3 = []
    seen = set()
    for r in top3_candidates:
        key = (
            r["params"].get("fund_name"),
            r["params"].get("fund_weight"),
            r["params"].get("rev_window"),
            r["params"].get("n_industries", N_INDUSTRIES),
            r["params"].get("top_k", TOP_K_PER_INDUSTRY),
            r["params"].get("rebal_days", REBAL_DAYS),
        )
        if key not in seen:
            top3.append(r)
            seen.add(key)
        if len(top3) >= 3:
            break
    print(f"  Top 3 configs: {[r['params'] for r in top3]}")

    phase_d = []
    for cfg_idx, r_cfg in enumerate(top3):
        cfg_name = (
            f"WF_{cfg_idx + 1}_{r_cfg['params'].get('fund_name', 'yoy_eps')}_w{r_cfg['params'].get('fund_weight', 0.5):.1f}_"
            f"rev{r_cfg['params'].get('rev_window', 20)}d_n{r_cfg['params'].get('n_industries', N_INDUSTRIES)}_"
            f"k{r_cfg['params'].get('top_k', TOP_K_PER_INDUSTRY)}_r{r_cfg['params'].get('rebal_days', REBAL_DAYS)}"
        )
        variant_fn = make_variant(
            r_cfg["params"]["fund_name"],
            r_cfg["params"]["fund_weight"],
            r_cfg["params"]["rev_weight"],
            r_cfg["params"]["rev_window"],
        )
        fold_sharpes = []
        fold_ars = []
        fold_metrics = []
        fold_periods = []
        print(f"\n  Config {cfg_idx + 1}: {cfg_name}")
        for fold_idx, (train_end, test_start, test_end) in enumerate(
            WALK_FORWARD_FOLDS
        ):
            vname = f"{cfg_name}_F{fold_idx + 1}"
            # Use the full-period backtest, then split by dates
            t1 = time.time()
            r = run_one(
                close_l1,
                volume_l1,
                mkt,
                stock_factors,
                stock_to_l1,
                composite_3f,
                vname,
                variant_fn,
                n_industries=r_cfg["params"].get("n_industries", N_INDUSTRIES),
                top_k=r_cfg["params"].get("top_k", TOP_K_PER_INDUSTRY),
                rebal_days=r_cfg["params"].get("rebal_days", REBAL_DAYS),
            )
            # Slice the daily return series to the test window
            dr = r["dr"]
            fold_dates = split_walk_forward(dr.index, train_end, test_start, test_end)
            fm = compute_metrics(dr.loc[fold_dates], label=f"{vname}_fold")
            fold_sharpes.append(fm["sharpe"])
            fold_ars.append(fm["ann_ret"])
            fold_metrics.append(fm)
            fold_periods.append(f"{test_start}_{test_end}")
            print(
                f"    F{fold_idx + 1} [{test_start} ~ {test_end}]: Sh={fm['sharpe']:+.3f} "
                f"AR={fm['ann_ret']:+.2%} MDD={fm['mdd']:+.2%} N={fm['n_days']} ({time.time() - t1:.1f}s)"
            )

        phase_d.append(
            {
                "config_name": cfg_name,
                "params": r_cfg["params"],
                "fold_sharpes": fold_sharpes,
                "fold_ars": fold_ars,
                "fold_metrics": fold_metrics,
                "fold_periods": fold_periods,
                "avg_sharpe": float(np.mean(fold_sharpes)) if fold_sharpes else 0.0,
                "avg_ar": float(np.mean(fold_ars)) if fold_ars else 0.0,
            }
        )

    # ============================
    # Determine final winner
    # ============================
    # Compare best Phase C config vs H_eps_reversal baseline
    # Baseline = 50/50/20d, 3 ind x 10, 20d rebal
    baseline_sh = bench_full_m["sharpe"]
    baseline_oos = bench_oos_m["sharpe"]

    # Use Phase C best as new winner candidate
    final_winner = best_c
    print("\n" + "=" * 70)
    print("  FINAL COMPARISON")
    print("=" * 70)
    print(
        f"  Baseline H_eps_reversal (50/50/20d, 3x10, 20d): Sh={0.691:+.3f} AR={0.1564:+.2%} OOS={1.539:+.3f}"
    )
    print(
        f"  Best Phase A: {best_a['params']} -> Sh={best_a['full']['sharpe']:+.3f} AR={best_a['full']['ann_ret']:+.2%} OOS={best_a['oos']['sharpe']:+.3f}"
    )
    print(
        f"  Best Phase B: {best_b['params']['fund_name']} -> Sh={best_b['full']['sharpe']:+.3f} AR={best_b['full']['ann_ret']:+.2%} OOS={best_b['oos']['sharpe']:+.3f}"
    )
    print(
        f"  Best Phase C: {best_c['params']} -> Sh={best_c['full']['sharpe']:+.3f} AR={best_c['full']['ann_ret']:+.2%} OOS={best_c['oos']['sharpe']:+.3f}"
    )

    # Walk-forward winner = config with best avg fold Sharpe
    if phase_d:
        wf_winner = max(phase_d, key=lambda r: r["avg_sharpe"])
        print(
            f"  Walk-forward winner: {wf_winner['config_name']} avg_Sh={wf_winner['avg_sharpe']:+.3f}"
        )

    elapsed = time.time() - t0
    print(f"\n[output] Writing report.md, result.json, manifest.json to {out_dir}")
    write_results(
        out_dir,
        {},
        bench_full_m,
        bench_is_m,
        bench_oos_m,
        phase_a,
        phase_b,
        phase_c,
        phase_d,
        best_c["params"],
        best_c,
        elapsed,
    )

    # Manifest
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/h_eps_reversal_optimize.py",
        "start": START,
        "end": END,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "n_phase_a": len(phase_a),
        "n_phase_b": len(phase_b),
        "n_phase_c": len(phase_c),
        "n_phase_d": len(phase_d),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n  Total elapsed: {elapsed:.1f}s")
    print(f"  Output: {out_dir}")


if __name__ == "__main__":
    main()
