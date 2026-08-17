#!/usr/bin/env python3
"""Gap C-2: N 行业数敏感性扫描 - 在 IS 2020-2024 上测试 N ∈ {3,4,5,6,7}.

用法:
    uv run python3 scripts/research/industry_n_industry_sensitivity.py

目的: 验证 N=4 是否为 Pareto 最优 (Sharpe / MDD / 换手).

输出:
    data_cache/temp/research/n_sensitivity_<run_id>/
        result.json   # 每 N 的 backtest 结果
        report.md     # 人读总结 + 判定
        manifest.json # run 元数据
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

warnings.filterwarnings("ignore")

# ── Config ──
IS_START = "2020-01-01"
IS_END = "2024-12-31"
N_VALUES = [3, 4, 5, 6, 7]
FIXED_K = 5
FIXED_R = 10
FIXED_W_EPS = 0.5
VARIANT = "N_eps_dmi"
OUT_ROOT = Path("data_cache/temp/research")


def _load_v2_module():
    """Dynamically import 01_industry_rotation_v2.py helpers."""
    v2_path = Path(
        "docs/research/industry_rotation_research/01_industry_rotation_v2.py"
    )
    spec = importlib.util.spec_from_file_location("ir_v2_n_sens", str(v2_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ir_v2_n_sens"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_is_data(mod):
    """Load 2020-2024 IS data (same as W1v2 setup, but only IS range)."""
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
        close_stock,
        volume_stock,
        change_pct_l1,
        stock_to_l1,
        lookback=20,
        top_n=5,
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


def is_pareto_optimal(
    points: list[dict], maximize=("sharpe",), minimize=("mdd", "avg_turnover")
) -> list[bool]:
    """For each point, return True if no other point dominates it.

    Dominance: other point is >= on all maximize AND <= on all minimize,
    and strictly > on at least one.
    """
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


def run_sensitivity():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"n_sensitivity_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Gap C-2: N 行业数敏感性扫描 (IS 2020-2024)")
    print(f"  固定: K={FIXED_K}, R={FIXED_R}, w_eps={FIXED_W_EPS}, variant={VARIANT}")
    print(f"  N sweep: {N_VALUES}")
    print("=" * 60)

    mod = _load_v2_module()

    print("\n[1/3] Loading IS data...")
    t_data = time.time()
    data = load_is_data(mod)
    print(f"  Data loaded: {time.time() - t_data:.1f}s")
    print(
        f"  L1: {data['close_l1'].shape[1]} ind, stock: {data['close_stock'].shape[1]} sym"
    )

    is_start = pd.Timestamp(IS_START)
    is_end = pd.Timestamp(IS_END)

    print("\n[2/3] Running backtest for each N...")
    rows = []
    for n in N_VALUES:
        t_n = time.time()
        result = mod.backtest_strategy(
            close_l1=data["close_l1"].loc[is_start:is_end],
            close_stock=data["close_stock"].loc[is_start:is_end],
            adv20=data["adv20"].loc[is_start:is_end],
            returns=data["returns"].loc[is_start:is_end],
            stock_factors=data["stock_factors"],
            stock_to_l1=data["stock_to_l1"],
            variant_name=VARIANT,
            composite_3f=data["composite_3f"].loc[is_start:is_end],
            money_flow_strength=data["money_flow_strength"].loc[is_start:is_end]
            if data["money_flow_strength"] is not None
            else None,
            dmi_panel=data["dmi_panel"].loc[is_start:is_end]
            if data["dmi_panel"] is not None
            else None,
            top_k_per_industry=FIXED_K,
            n_industries=n,
            rebal_days=FIXED_R,
            w_eps=FIXED_W_EPS,
            w_rev=1.0 - FIXED_W_EPS,
            rev_window=20,
        )
        rows.append(
            {
                "n": n,
                "sharpe": float(result.get("sharpe", 0.0)),
                "ann_ret": float(result.get("ann_ret", 0.0)),
                "mdd": float(result.get("mdd", 0.0)),
                "avg_turnover": float(result.get("avg_turnover", 0.0)),
                "win_rate": float(result.get("win_rate", 0.0)),
                "n_days": int(result.get("n_days", 0)),
            }
        )
        print(
            f"  N={n}  Sh={rows[-1]['sharpe']:.3f}  AR={rows[-1]['ann_ret']:+.2%}  "
            f"MDD={rows[-1]['mdd']:.2%}  Turn={rows[-1]['avg_turnover']:.1%}  "
            f"({time.time() - t_n:.1f}s)"
        )

    print("\n[3/3] Pareto analysis...")
    pareto_flags = is_pareto_optimal(rows)
    pareto_ns = [rows[i]["n"] for i, f in enumerate(pareto_flags) if f]
    print(f"  Pareto-optimal N: {pareto_ns}")

    current_n = 4
    current_n_pareto = 4 in pareto_ns
    print(f"  Current N={current_n} on Pareto front: {current_n_pareto}")

    if current_n_pareto:
        decision = "GO"
        reason = f"N=4 在 Pareto 前沿 (Pareto set: {pareto_ns}), 当前选择稳健"
    else:
        decision = "REVIEW"
        best_n = pareto_ns[0] if pareto_ns else N_VALUES[0]
        decision = "REVIEW"
        reason = (
            f"N=4 不在 Pareto 前沿 (Pareto set: {pareto_ns}); "
            f"建议评估 N={best_n} 是否需要触发新一轮 W1v2 重跑"
        )
    print(f"  判定: {decision}")
    print(f"  理由: {reason}")

    # ── 三件套 ──
    result_json = {
        "run_id": run_id,
        "is_start": IS_START,
        "is_end": IS_END,
        "fixed_params": {
            "K": FIXED_K,
            "R": FIXED_R,
            "w_eps": FIXED_W_EPS,
            "variant": VARIANT,
        },
        "results": rows,
        "pareto_optimal_n": pareto_ns,
        "current_n_4_pareto": current_n_pareto,
        "decision": {"status": decision, "reason": reason},
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = []
    lines.append("# Gap C-2: N 行业数敏感性扫描 (IS 2020-2024)")
    lines.append("")
    lines.append(f"**Variant**: {VARIANT}")
    lines.append(f"**Fixed**: K={FIXED_K}, R={FIXED_R}, w_eps={FIXED_W_EPS}")
    lines.append(f"**IS range**: {IS_START} ~ {IS_END}")
    lines.append("")

    lines.append("## N × 指标")
    lines.append("")
    lines.append("| N | Sharpe | AnnRet | MDD | Turnover | WinRate | Days | Pareto |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for r, p in zip(rows, pareto_flags, strict=False):
        mark = "✅" if p else ""
        if r["n"] == 4:
            mark = "✅ (current)" if p else "❌ (current)"
        lines.append(
            f"| {r['n']} | {r['sharpe']:.3f} | {r['ann_ret']:+.2%} | {r['mdd']:.2%} | "
            f"{r['avg_turnover']:.1%} | {r['win_rate']:.1%} | {r['n_days']} | {mark} |"
        )
    lines.append("")

    lines.append("## Pareto front")
    lines.append("")
    lines.append(f"- **Pareto-optimal N**: {pareto_ns}")
    lines.append(f"- **当前 N=4 是否在 Pareto front**: {current_n_pareto}")
    lines.append(f"- **判定**: {decision}")
    lines.append(f"- **理由**: {reason}")
    lines.append("")
    lines.append("注: Pareto front 基于 (Sharpe ↑, MDD ↓, AvgTurnover ↓) 三维度.")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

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
        "script": "scripts/research/industry_n_industry_sensitivity.py",
        "is_start": IS_START,
        "is_end": IS_END,
        "n_values": N_VALUES,
        "fixed_params": {
            "K": FIXED_K,
            "R": FIXED_R,
            "w_eps": FIXED_W_EPS,
            "variant": VARIANT,
        },
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n  输出: {out_dir}")
    print(f"  总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_sensitivity()
