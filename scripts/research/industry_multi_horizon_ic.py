#!/usr/bin/env python3
"""M7: Multi-horizon IC 诊断 (5d/10d/20d/60d) — v3 addendum.

复用 v2 数据流 + composite_3f 构造, 在 4 个 horizon 上做截面 Spearman IC,
判断最优 rebal cadence.

决策门 (per v3 plan §2.7):
  - DOUBLE: 任意 horizon |IC| > 10d |IC| x 1.2 -> 切到该 horizon
  - NO-OP: 10d 已最优, 锁基准
  - NO-GO: 所有 horizon |IC| <= 0.05, 行业反转假设弱化
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as t_dist

warnings.filterwarnings("ignore")

OUT_ROOT = Path("data_cache/temp/research")
HORIZONS = [5, 10, 20, 60]
BASELINE_HORIZON = 10
START = "2014-01-01"
END = "2026-06-30"


def _load_v2():
    p = Path("docs/research/industry_rotation_research/01_industry_rotation_v2.py")
    spec = importlib.util.spec_from_file_location("ir_v2_m7", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_data(mod):
    """Reuse v2's main pipeline to get composite_3f + close_l1."""
    print("[1/3] Loading industry + market data via v2 pipeline...")
    t1 = time.time()
    con = duckdb.connect()
    panels = mod.load_industry_daily_l1(con)
    close_l1 = panels["close"]
    volume_l1 = panels["volume"]
    stock_to_l1 = mod.load_stock_l1_mapping()
    cache = mod.FactorCache()
    mkt = mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    prosperity = mod.load_prosperity_l1(con)

    close_l1_self = mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, min_stocks_per_industry=5
    )
    volume_l1_self = mod.compute_industry_volume(
        volume_stock, stock_to_l1, min_stocks_per_industry=5
    )
    common_l1 = close_l1.columns.intersection(close_l1_self.columns)
    close_l1_all = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common_l1],
            close_l1.loc["2020-01-01":, common_l1],
        ]
    )
    volume_l1_all = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common_l1],
            volume_l1.loc["2020-01-01":, common_l1],
        ]
    )
    print(f"  close_l1: {close_l1_all.shape}, prosperity: {prosperity.shape}")

    print("[2/3] Reconstructing composite_3f...")
    momentum_60d = mod.compute_momentum_sharpe(close_l1_all, window=60)
    crowding_davol = mod.compute_davol(volume_l1_all, window=20)
    mom_z = mod.zscore_cross_section(momentum_60d)
    crowd_z = mod.zscore_cross_section(crowding_davol)
    pros_z = mod.zscore_cross_section(prosperity)
    composite_3f = mom_z - crowd_z + 0.5 * pros_z
    print(f"  composite_3f: {composite_3f.shape}, total load: {time.time() - t1:.1f}s")
    return composite_3f, close_l1_all


def _ic_per_horizon(composite_3f, close_l1, horizon):
    """Daily cross-sectional Spearman IC between composite_3f[t] and forward h-day return."""
    fwd_ret = close_l1.pct_change(horizon, fill_method=None).shift(-horizon)
    common_dates = composite_3f.index.intersection(fwd_ret.index)
    f = composite_3f.loc[common_dates]
    r = fwd_ret.loc[common_dates]
    valid = f.notna().any(axis=1) & r.notna().any(axis=1)
    f = f.loc[valid]
    r = r.loc[valid]

    ic_list: list[tuple] = []
    for dt in f.index:
        f_row = f.loc[dt]
        r_row = r.loc[dt]
        mask = f_row.notna() & r_row.notna()
        if mask.sum() < 5:
            continue
        rho, _ = spearmanr(f_row[mask].values, r_row[mask].values)
        if not np.isnan(rho):
            ic_list.append((dt, float(rho)))
    if not ic_list:
        return {
            "horizon": horizon,
            "n_obs": 0,
            "mean_ic": None,
            "std_ic": None,
            "ir": None,
            "t_stat": None,
            "p_value": None,
        }
    ic_series = pd.Series([v for _, v in ic_list], index=[d for d, _ in ic_list])
    n = len(ic_series)
    mean = float(ic_series.mean())
    std = float(ic_series.std(ddof=1))
    ir = mean / std if std > 0 else 0.0
    t_stat = mean / (std / np.sqrt(n)) if std > 0 else 0.0
    p_val = float(2 * (1 - t_dist.cdf(abs(t_stat), df=n - 1)))
    return {
        "horizon": horizon,
        "n_obs": n,
        "mean_ic": mean,
        "std_ic": std,
        "ir": ir,
        "t_stat": t_stat,
        "p_value": p_val,
        "first5": [float(x) for x in ic_series.iloc[:5]],
        "last5": [float(x) for x in ic_series.iloc[-5:]],
    }


def _decide(horizon_results):
    ic_10 = next((h for h in horizon_results if h["horizon"] == BASELINE_HORIZON), None)
    if ic_10 is None or ic_10["mean_ic"] is None:
        return "BLOCKED (baseline 10d missing)", None
    ic_10_abs = abs(ic_10["mean_ic"])
    if all(h["mean_ic"] is None or abs(h["mean_ic"]) <= 0.05 for h in horizon_results):
        return "NO-GO (all horizons |IC| <= 0.05, 行业反转假设弱化)", None
    best = max(
        horizon_results,
        key=lambda h: abs(h["mean_ic"]) if h["mean_ic"] is not None else 0,
    )
    if best["horizon"] != BASELINE_HORIZON and abs(best["mean_ic"]) > 1.2 * ic_10_abs:
        return (
            f"DOUBLE (切到 {best['horizon']}d, IC {best['mean_ic']:+.4f} vs 10d {ic_10['mean_ic']:+.4f})",
            best["horizon"],
        )
    return "NO-OP (10d 已最优, 锁基准)", BASELINE_HORIZON


def _build_report(run_id, params, horizon_results, decision, target_h, wall_sec):
    out = ["# M7 Multi-horizon IC 诊断报告", ""]
    out.append(f"**Run ID**: {run_id}")
    out.append(f"**Params**: {params}")
    out.append(f"**Wall time**: {wall_sec:.1f}s")
    out.append("")
    out.append("## 1. 4 Horizon IC 对比 (daily cross-section Spearman)")
    out.append("")
    out.append("| Horizon | n_obs | mean IC | std IC | IR | t-stat | p-value |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|")
    for h in horizon_results:
        if h["mean_ic"] is None:
            out.append(f"| {h['horizon']}d | 0 | N/A | N/A | N/A | N/A | N/A |")
        else:
            out.append(
                f"| {h['horizon']}d | {h['n_obs']} | {h['mean_ic']:+.4f} | "
                f"{h['std_ic']:.4f} | {h['ir']:+.3f} | {h['t_stat']:+.2f} | {h['p_value']:.4f} |"
            )
    out.append("")
    out.append("## 2. 决策")
    out.append("")
    out.append(f"**{decision}**")
    if target_h:
        out.append(f"**目标 Horizon**: `{target_h}d`")
    out.append("")
    out.append("**Notes**:")
    out.append(
        "- composite_3f IC 在行业层通常为负 (反转信号: 低 composite -> 高 forward return)"
    )
    out.append("- 决策门基于 |IC| 比较 (复 1.2x 阈值), 不是 IC 本身符号")
    out.append(
        "- 若 DOUBLE 切到非 10d horizon, 必须配合 W1 重做 + paper trading 实测 (v3 计划)"
    )
    out.append(
        "- 若 NO-GO, 行业反转假设弱化, 建议回到 v3 H_eps_reversal + M5 hybrid 重评估"
    )
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true", help="仅算 5d 一个 horizon 做 smoke test"
    )
    parser.add_argument(
        "--horizons", type=str, default=None, help="逗号分隔 horizon, e.g. '5,10,20,60'"
    )
    args = parser.parse_args()

    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"multi_horizon_ic_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("  M7: Multi-horizon IC 诊断")
    print("=" * 60)

    mod = _load_v2()
    composite_3f, close_l1 = _load_data(mod)

    if args.horizons:
        horizons = [int(h) for h in args.horizons.split(",")]
    elif args.quick:
        horizons = [5]
    else:
        horizons = HORIZONS

    print(f"\n[3/3] Computing IC at horizons {horizons}...")
    horizon_results = []
    for h in horizons:
        print(f"  Horizon {h}d...", end="", flush=True)
        t1 = time.time()
        res = _ic_per_horizon(composite_3f, close_l1, h)
        res["wall_sec"] = round(time.time() - t1, 1)
        horizon_results.append(res)
        if res["mean_ic"] is None:
            print(" n=0, skipped")
        else:
            print(
                f" n={res['n_obs']}, IC={res['mean_ic']:+.4f}, IR={res['ir']:+.3f}, t={res['t_stat']:+.2f}, {res['wall_sec']}s"
            )

    decision, target_h = _decide(horizon_results)
    print(f"\nDecision: {decision}")

    wall_sec = time.time() - t0
    params = {
        "horizons": horizons,
        "baseline_horizon": BASELINE_HORIZON,
        "start": START,
        "end": END,
    }
    result = {
        "run_id": run_id,
        "params": params,
        "horizon_results": horizon_results,
        "decision": decision,
        "target_horizon": target_h,
        "wall_sec": round(wall_sec, 1),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_multi_horizon_ic.py",
        "command": "uv run python3 scripts/research/industry_multi_horizon_ic.py",
        "exit_code": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": wall_sec,
        "decision": decision,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(out_dir / "report.md", "w") as f:
        f.write(
            _build_report(run_id, params, horizon_results, decision, target_h, wall_sec)
        )
    print(f"\nOutput: {out_dir}\nWall: {wall_sec:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
