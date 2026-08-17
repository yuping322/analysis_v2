#!/usr/bin/env python3
"""M8: 24 个月真正 OOS 复核 — IS 一次性 grid + locked params + OOS 一次性 test.

设计:
  IS:  2014-01 ~ 2022-12 (9 年)
  OOS: 2023-01 ~ 2026-06 (3.5 年)
  Grid: N x K x R x w_eps = 6 x 3 x 3 x 3 = 162 cells
  Strategy: H+N 等权 50/50 (per P1 Gap A 推荐)
  Lock: IS 上 Pareto 最优 (Sharpe+, MDD-, Turnover-) 单一组
  Test: locked params 跑 OOS 一次性, 不回头

用法:
    uv run python3 scripts/research/industry_oos_locked_recheck.py [--quick]

输出:
    data_cache/temp/research/oos_locked_recheck_<run_id>/
        result.json    # IS grid 162 cells + best + OOS locked + decision
        report.md      # 人读总结
        manifest.json  # run 元数据

判定门 (per addendum §3.4):
    OOS locked Sharpe >= 0.5  -> GO
    OOS locked Sharpe in [0.3, 0.5) -> REVIEW
    OOS locked Sharpe < 0.3   -> FAIL
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Frozen splits ──
IS_START = "2014-01-01"
IS_END = "2022-12-31"
OOS_START = "2023-01-01"
OOS_END = "2026-06-30"

# ── 4D grid ──
GRID_N = [3, 4, 5, 6, 7, 8]
GRID_K = [3, 5, 7]
GRID_R = [5, 10, 15]
GRID_W_EPS = [0.3, 0.5, 0.7]

# ── Frozen params (NOT swept) ──
FROZEN = {
    "min_price": 2.0,
    "min_liq_rank": 0.3,
    "use_market_gate": True,
    "gate_breadth_threshold": 0.25,
    "gate_vol_spike_multiple": 2.5,
    "w_rev": 0.5,
    "rev_window": 20,
}

# H+N 等权 per P1 Gap A
H_N_WEIGHTS = {"H_eps_reversal": 0.5, "N_eps_dmi": 0.5}

# ── Decision thresholds ──
GO_SHARPE = 0.5
REVIEW_FLOOR = 0.3

OUT_ROOT = Path("data_cache/temp/research")


def _load_v2_module():
    v2_path = Path(
        "docs/research/industry_rotation_research/01_industry_rotation_v2.py"
    )
    spec = importlib.util.spec_from_file_location("ir_oos_locked", str(v2_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ir_oos_locked"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_full_data(mod):
    """Load full 2014-2026 data; IS/OOS slicing done per call."""
    from analysis_v2.core import FactorCache

    con = duckdb.connect()
    panels = mod.load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]

    cache = FactorCache()
    stock_to_l1 = mod.load_stock_l1_mapping()
    mkt = mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    close_l1_self = mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, 5
    )
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = mod.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )

    change_pct_l1 = mod.compute_industry_change_pct(close_l1)
    prosperity = mod.load_prosperity_l1(con)

    momentum_60d = mod.compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = mod.compute_davol(volume_l1, window=20)
    composite_3f = (
        mod.zscore_cross_section(momentum_60d)
        - mod.zscore_cross_section(crowding_davol)
        + 0.5 * mod.zscore_cross_section(prosperity)
    )

    stock_factors = mod.load_stock_factors(cache)
    money_flow_strength = mod.compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = mod.compute_dmi_panel(high_stock, low_stock, close_stock, period=14)

    return {
        "close_l1": close_l1,
        "close_stock": close_stock,
        "adv20": adv20,
        "returns": returns,
        "stock_factors": stock_factors,
        "stock_to_l1": stock_to_l1,
        "composite_3f": composite_3f,
        "money_flow_strength": money_flow_strength,
        "dmi_panel": dmi_panel,
    }


def _slice_data(data, start, end):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return {
        "close_l1": data["close_l1"].loc[s:e],
        "close_stock": data["close_stock"].loc[s:e],
        "adv20": data["adv20"].loc[s:e],
        "returns": data["returns"].loc[s:e],
        "composite_3f": data["composite_3f"].loc[s:e],
        "money_flow_strength": (
            data["money_flow_strength"].loc[s:e]
            if data["money_flow_strength"] is not None
            else None
        ),
        "dmi_panel": (
            data["dmi_panel"].loc[s:e] if data["dmi_panel"] is not None else None
        ),
        "stock_factors": data["stock_factors"],
        "stock_to_l1": data["stock_to_l1"],
    }


def run_backtest_hn(mod, data, n, k, r, w_eps):
    """Run H+N 50/50 blend; return aggregate metrics."""
    h_res = mod.backtest_strategy(
        close_l1=data["close_l1"],
        close_stock=data["close_stock"],
        adv20=data["adv20"],
        returns=data["returns"],
        stock_factors=data["stock_factors"],
        stock_to_l1=data["stock_to_l1"],
        variant_name="H_eps_reversal",
        composite_3f=data["composite_3f"],
        money_flow_strength=data["money_flow_strength"],
        dmi_panel=data["dmi_panel"],
        top_k_per_industry=k,
        n_industries=n,
        rebal_days=r,
        w_eps=w_eps,
        **FROZEN,
    )
    n_res = mod.backtest_strategy(
        close_l1=data["close_l1"],
        close_stock=data["close_stock"],
        adv20=data["adv20"],
        returns=data["returns"],
        stock_factors=data["stock_factors"],
        stock_to_l1=data["stock_to_l1"],
        variant_name="N_eps_dmi",
        composite_3f=data["composite_3f"],
        money_flow_strength=data["money_flow_strength"],
        dmi_panel=data["dmi_panel"],
        top_k_per_industry=k,
        n_industries=n,
        rebal_days=r,
        w_eps=w_eps,
        **FROZEN,
    )
    h_ret = h_res.get("daily_ret", pd.Series(dtype=float)).dropna()
    n_ret = n_res.get("daily_ret", pd.Series(dtype=float)).dropna()
    common_idx = h_ret.index.intersection(n_ret.index)
    if len(common_idx) < 60:
        return {
            "sharpe": 0.0,
            "ann_ret": 0.0,
            "mdd": 0.0,
            "n_days": 0,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
        }
    blend = 0.5 * h_ret.reindex(common_idx) + 0.5 * n_ret.reindex(common_idx)
    n = len(blend)
    ann = float(np.exp(np.log1p(blend).sum() * 252 / n) - 1)
    std = float(blend.std())
    sharpe = float(blend.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + blend.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((blend > 0).mean())
    avg_turn = (h_res.get("avg_turnover", 0) + n_res.get("avg_turnover", 0)) / 2
    return {
        "sharpe": sharpe,
        "ann_ret": ann,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
    }


def is_pareto_optimal(points, maximize=("sharpe",), minimize=("mdd", "avg_turnover")):
    n = len(points)
    flags = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            pi, pj = points[i], points[j]
            better_max = all(pj[m] >= pi[m] for m in maximize)
            better_min = all(pj[m] <= pi[m] for m in minimize)
            strictly_better = any(pj[m] > pi[m] for m in maximize) or any(
                pj[m] < pi[m] for m in minimize
            )
            if better_max and better_min and strictly_better:
                flags[i] = False
                break
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true", help="Quick smoke test: 3 cells instead of 162"
    )
    args = parser.parse_args()

    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"oos_locked_recheck_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  M8: 真正 OOS 复核 — IS grid + locked params + OOS test")
    print(f"  IS:  {IS_START} ~ {IS_END}")
    print(f"  OOS: {OOS_START} ~ {OOS_END}")
    if args.quick:
        print("  --quick: 3 cells for smoke test")
    print("=" * 60)

    mod = _load_v2_module()

    print("\n[1/4] Loading full data (2014-2026)...")
    t_data = time.time()
    data = load_full_data(mod)
    print(f"  Data loaded: {time.time() - t_data:.1f}s")
    print(
        f"  L1: {data['close_l1'].shape[1]} ind, "
        f"stock: {data['close_stock'].shape[1]} sym"
    )

    is_data = _slice_data(data, IS_START, IS_END)
    oos_data = _slice_data(data, OOS_START, OOS_END)

    if args.quick:
        grid_iter = list(product(GRID_N[:2], GRID_K[:2], GRID_R[:1], GRID_W_EPS[:1]))
    else:
        grid_iter = list(product(GRID_N, GRID_K, GRID_R, GRID_W_EPS))
    print(f"\n[2/4] Running IS grid ({len(grid_iter)} cells, H+N 50/50)...")
    t_is = time.time()
    is_rows = []
    for i, (n, k, r, w) in enumerate(grid_iter, 1):
        t_cell = time.time()
        m = run_backtest_hn(mod, is_data, n, k, r, w)
        is_rows.append(
            {
                "n": n,
                "k": k,
                "r": r,
                "w_eps": w,
                "sharpe": m["sharpe"],
                "ann_ret": m["ann_ret"],
                "mdd": m["mdd"],
                "win_rate": m["win_rate"],
                "avg_turnover": m["avg_turnover"],
                "n_days": m["n_days"],
            }
        )
        if i % 20 == 0 or i == len(grid_iter):
            print(
                f"  [{i:>3}/{len(grid_iter)}] n={n},k={k},r={r},w={w} "
                f"sh={m['sharpe']:.3f} ar={m['ann_ret']:+.3f} "
                f"mdd={m['mdd']:.3f} ({time.time() - t_cell:.1f}s)"
            )
    print(f"  IS grid done: {time.time() - t_is:.1f}s")

    # Pareto-optimal params
    pareto_flags = is_pareto_optimal(is_rows)
    pareto_rows = [r for r, f in zip(is_rows, pareto_flags, strict=False) if f]
    pareto_sorted = sorted(pareto_rows, key=lambda x: -x["sharpe"])
    if not pareto_sorted:
        print("  WARN: no Pareto-optimal cell found; using top-Sharpe IS cell")
        pareto_sorted = sorted(is_rows, key=lambda x: -x["sharpe"])
    best = pareto_sorted[0]
    print(
        f"\n[3/4] Locked params: N={best['n']}, K={best['k']}, "
        f"R={best['r']}, w_eps={best['w_eps']} "
        f"(IS sh={best['sharpe']:.3f}, ar={best['ann_ret']:+.3f}, "
        f"mdd={best['mdd']:.3f})"
    )

    print("\n[4/4] Running OOS test (locked params, 一次性, 不回头)...")
    t_oos = time.time()
    oos_m = run_backtest_hn(
        mod, oos_data, best["n"], best["k"], best["r"], best["w_eps"]
    )
    print(f"  OOS locked done: {time.time() - t_oos:.1f}s")
    print(
        f"  OOS Sharpe: {oos_m['sharpe']:.3f}, AR: {oos_m['ann_ret']:+.3f}, "
        f"MDD: {oos_m['mdd']:.3f}"
    )

    is_to_oos_drop = best["sharpe"] - oos_m["sharpe"]
    if oos_m["sharpe"] >= GO_SHARPE:
        decision = "GO"
    elif oos_m["sharpe"] >= REVIEW_FLOOR:
        decision = "REVIEW"
    else:
        decision = "FAIL"

    result = {
        "run_id": run_id,
        "is_period": [IS_START, IS_END],
        "oos_period": [OOS_START, OOS_END],
        "strategy": "H+N 50/50 equal weight",
        "quick_mode": args.quick,
        "is_grid": {
            "n_cells": len(is_rows),
            "all_results": is_rows,
            "pareto_count": len(pareto_rows),
            "best_is_params": {
                "n": best["n"],
                "k": best["k"],
                "r": best["r"],
                "w_eps": best["w_eps"],
            },
            "best_is_metrics": {
                "sharpe": best["sharpe"],
                "ann_ret": best["ann_ret"],
                "mdd": best["mdd"],
                "avg_turnover": best["avg_turnover"],
                "n_days": best["n_days"],
            },
        },
        "oos_locked": {
            "params": best,  # same as best_is_params, for clarity
            "sharpe": oos_m["sharpe"],
            "ann_ret": oos_m["ann_ret"],
            "mdd": oos_m["mdd"],
            "win_rate": oos_m["win_rate"],
            "avg_turnover": oos_m["avg_turnover"],
            "n_days": oos_m["n_days"],
        },
        "is_to_oos_drop": is_to_oos_drop,
        "decision": decision,
        "go_threshold": GO_SHARPE,
        "review_floor": REVIEW_FLOOR,
    }

    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Manifest
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_oos_locked_recheck.py",
        "command": f"uv run python3 scripts/research/industry_oos_locked_recheck.py{' --quick' if args.quick else ''}",
        "exit_code": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": time.time() - t0,
        "is_period": [IS_START, IS_END],
        "oos_period": [OOS_START, OOS_END],
        "n_grid_cells": len(is_rows),
        "decision": decision,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Report
    report = _build_report(result)
    with open(out_dir / "report.md", "w") as f:
        f.write(report)

    print(f"\n{'=' * 60}")
    print(
        f"  Decision: {decision}  (OOS locked Sh={oos_m['sharpe']:.3f}, "
        f"IS->OOS drop={is_to_oos_drop:+.3f})"
    )
    print(f"  Output: {out_dir}")
    print(f"  Wall time: {time.time() - t0:.1f}s")
    print("=" * 60)


def _build_report(r):
    best = r["is_grid"]["best_is_params"]
    is_m = r["is_grid"]["best_is_metrics"]
    oos_m = r["oos_locked"]
    pareto_n = r["is_grid"]["pareto_count"]
    lines = [
        "# M8 真正 OOS 复核报告",
        "",
        f"**Run ID**: {r['run_id']}  ",
        f"**Strategy**: {r['strategy']}  ",
        f"**IS 区间**: {r['is_period'][0]} ~ {r['is_period'][1]} (9 年)  ",
        f"**OOS 区间**: {r['oos_period'][0]} ~ {r['oos_period'][1]} (3.5 年)  ",
        f"**IS grid cells**: {r['is_grid']['n_cells']} (Pareto: {pareto_n})",
        "",
        "## 1. Locked Params (IS Pareto 最优)",
        "",
        "| Param | Value |",
        "|---|---|",
        f"| N (industries) | {best['n']} |",
        f"| K (stocks per industry) | {best['k']} |",
        f"| R (rebal days) | {best['r']} |",
        f"| w_eps | {best['w_eps']} |",
        "",
        "## 2. IS vs OOS Metrics",
        "",
        "| Metric | IS (locked) | OOS (一次性 test) | Delta |",
        "|---|---:|---:|---:|",
        f"| Sharpe | {is_m['sharpe']:.3f} | {oos_m['sharpe']:.3f} | "
        f"{r['is_to_oos_drop']:+.3f} |",
        f"| AnnRet | {is_m['ann_ret']:+.3f} | {oos_m['ann_ret']:+.3f} | "
        f"{(oos_m['ann_ret'] - is_m['ann_ret']) * 100:+.1f}pp |",
        f"| MDD | {is_m['mdd']:.3f} | {oos_m['mdd']:.3f} | "
        f"{(oos_m['mdd'] - is_m['mdd']) * 100:+.1f}pp |",
        f"| AvgTurnover | {is_m['avg_turnover']:.3f} | "
        f"{oos_m['avg_turnover']:.3f} | "
        f"{(oos_m['avg_turnover'] - is_m['avg_turnover']) * 100:+.1f}pp |",
        f"| WinRate | — | {oos_m['win_rate']:.3f} | — |",
        f"| N days | {is_m['n_days']} | {oos_m['n_days']} | — |",
        "",
        "## 3. Decision",
        "",
        f"**OOS locked Sharpe = {oos_m['sharpe']:.3f}**  ",
        f"阈值: GO >= {r['go_threshold']}, REVIEW >= {r['review_floor']}, "
        f"FAIL < {r['review_floor']}",
        "",
        f"**判定: {r['decision']}**",
        "",
    ]
    if r["decision"] == "GO":
        lines += [
            "OOS locked Sharpe >= 0.5, 真正 OOS 通过. v3 计划继续推进.",
        ]
    elif r["decision"] == "REVIEW":
        lines += [
            "OOS locked Sharpe 在 [0.3, 0.5), 需评估 v3 M1 per-window 是否过度拟合.",
            "若 IS->OOS drop < 0.2, 仍可推进, 否则回 P2 评估.",
        ]
    else:
        lines += [
            "OOS locked Sharpe < 0.3, 整个 v3 计划重做. H+N 等权 OOS 真实弱.",
            "需重新设计策略或更换 baseline.",
        ]
    lines += [
        "",
        "## 4. 红条",
        "",
        "- 本脚本 IS cutoff = 2022-12-31 硬切, 不允许跨切",
        "- IS grid 跑完前不允许调整参数范围 / 数据范围 / 决策门门槛",
        "- 不允许把 M8 OOS 结果写回 v3 M1 报告 (防新一轮窥探)",
        "",
        "**Wall time**: 见 manifest.json",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
