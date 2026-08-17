#!/usr/bin/env python3
"""M1 强化: expanding + rolling 双向 walk-forward 对照 (addendum §2.3).

背景:
  v3 M1 是 expanding window (train 起点固定 2018-01, 每窗独立 grid).
  用户反馈: 缺 rolling dynamic step. 本脚本加 rolling (固定 train 18m, step 6m).

用法:
    uv run python3 scripts/research/industry_w1_v3_n_sensitivity_wf.py
    uv run python3 scripts/research/industry_w1_v3_n_sensitivity_wf.py --quick
    uv run python3 scripts/research/industry_w1_v3_n_sensitivity_wf.py --train-months 24

输出:
    data_cache/temp/research/w1v3_rolling_<run_id>/
        result.json    # expanding + rolling OOS Sharpe + decision
        report.md      # 人读对比表
        manifest.json  # run 元数据

决策门 (addendum §2.3):
    PASS:    rolling OOS avg Sharpe >= 0.5  AND  |rolling - expanding| < 0.2
    REVIEW:  0.4 <= rolling < 0.5  OR     0.2 <= |偏差| < 0.5
    FAIL:    rolling < 0.4                  OR     |偏差| >= 0.5

红条 (addendum §3.6 通用):
    - 不允许在跑出 OOS 后调参数范围 / 数据范围
    - 不允许 M8 locked OOS 与本脚本结果混合 (各跑各的)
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

# ── Frozen config ──
START = "2020-01-01"
END = "2026-06-30"
MIN_TRAIN_MONTHS = 18  # rolling 用
TEST_MONTHS = 6
STEP_MONTHS = 6  # rolling step
PURGE_DAYS = 10
EXPANDING_MIN_TRAIN = 24

# 4D param grid (与 M8 一致, 但缩小以加速)
GRID_N = [4, 5, 6, 7]
GRID_K = [3, 5]
GRID_R = [10]
GRID_W_EPS = [0.3, 0.5, 0.7]
# 4 x 2 x 1 x 3 = 24 cells per window

VARIANT = "N_eps_dmi"  # v3 M1 主策略
USE_MARKET_GATE = True  # v3 baseline default

OUT_ROOT = Path("data_cache/temp/research")


def _load_wf_module():
    """Load scripts/research/industry_rotation_walkforward.py as a module."""
    wf_path = Path("scripts/research/industry_rotation_walkforward.py")
    spec = importlib.util.spec_from_file_location("ir_wf", str(wf_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ir_wf"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_v2_module():
    """Load docs/research/industry_rotation_research/01_industry_rotation_v2.py."""
    v2_path = Path(
        "docs/research/industry_rotation_research/01_industry_rotation_v2.py"
    )
    spec = importlib.util.spec_from_file_location("ir_v2", str(v2_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ir_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def rolling_windows(
    start: str = START,
    end: str = END,
    train_months: int = MIN_TRAIN_MONTHS,
    test_months: int = TEST_MONTHS,
    step_months: int = STEP_MONTHS,
    purge_days: int = PURGE_DAYS,
) -> list[dict]:
    """Generate rolling walk-forward windows (fixed train length).

    Each window: train = [t - train_months, t - purge_days], test = [t, t + test_months].
    t advances by step_months each iteration.
    """
    train_start = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    first_test_start = train_start + pd.DateOffset(months=train_months)

    windows = []
    wi = 0
    test_start = first_test_start
    while test_start + pd.DateOffset(months=test_months) <= end_ts:
        test_end = (
            test_start + pd.DateOffset(months=test_months) - pd.DateOffset(days=1)
        )
        train_end = test_start - pd.DateOffset(days=purge_days + 1)
        train_s = test_start - pd.DateOffset(months=train_months)
        if train_s < train_start:
            test_start = test_start + pd.DateOffset(months=step_months)
            continue
        wi += 1
        windows.append(
            {
                "train_start": str(train_s.date()),
                "train_end": str(train_end.date()),
                "test_start": str(test_start.date()),
                "test_end": str(test_end.date()),
                "window_id": f"r{wi:02d}",
            }
        )
        test_start = test_start + pd.DateOffset(months=step_months)
    return windows


def make_param_grid() -> list[dict]:
    grid = []
    for n, k, r, w in product(GRID_N, GRID_K, GRID_R, GRID_W_EPS):
        grid.append(
            {
                "n_industries": n,
                "top_k_per_industry": k,
                "rebal_days": r,
                "w_eps": w,
            }
        )
    return grid


def _compute_diffs(v1_mod, v2_mod):
    """Load all required panels once (cached)."""
    from analysis_v2.core import FactorCache

    print("\n[1/5] Loading data (full 2014-2026, shared with M8)...")
    t0 = time.time()
    con = duckdb.connect()
    panels = v2_mod.load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]

    cache = FactorCache()
    stock_to_l1 = v2_mod.load_stock_l1_mapping()
    mkt = v2_mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    close_l1_self = v2_mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, 5
    )
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = v2_mod.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )

    change_pct_l1 = v2_mod.compute_industry_change_pct(close_l1)
    prosperity = v2_mod.load_prosperity_l1(con)

    momentum_60d = v2_mod.compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = v2_mod.compute_davol(volume_l1, window=20)
    composite_3f = (
        v2_mod.zscore_cross_section(momentum_60d)
        - v2_mod.zscore_cross_section(crowding_davol)
        + 0.5 * v2_mod.zscore_cross_section(prosperity)
    )

    stock_factors = v2_mod.load_stock_factors(cache)
    money_flow_strength = v2_mod.compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = v2_mod.compute_dmi_panel(high_stock, low_stock, close_stock, period=14)

    print(f"  Data loaded in {time.time() - t0:.1f}s")
    print(f"  close_l1: {close_l1.shape}, close_stock: {close_stock.shape}")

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


def _analyze_rolling(wf_results: list[dict]) -> dict:
    """Compare rolling + expanding OOS metrics."""
    ok = [r for r in wf_results if r["status"] == "ok"]
    if not ok:
        return {"error": "no successful windows"}

    rolling = [r for r in ok if r["window_id"].startswith("r")]
    expanding = [r for r in ok if r["window_id"].startswith("w")]

    def stats(rs):
        if not rs:
            return None
        sh = [r["test_sharpe"] for r in rs]
        return {
            "n_windows": len(rs),
            "avg_oos_sharpe": float(np.mean(sh)),
            "median_oos_sharpe": float(np.median(sh)),
            "min_oos_sharpe": float(np.min(sh)),
            "max_oos_sharpe": float(np.max(sh)),
            "oos_sharpe_std": float(np.std(sh)),
            "avg_oos_ar": float(np.mean([r["test_ar"] for r in rs])),
            "avg_oos_mdd": float(np.mean([r["test_mdd"] for r in rs])),
        }

    rs_stats = stats(rolling)
    es_stats = stats(expanding)

    diff = None
    if rs_stats and es_stats:
        diff = {
            "rolling_minus_expanding_sharpe": round(
                rs_stats["avg_oos_sharpe"] - es_stats["avg_oos_sharpe"], 4
            ),
        }

    # Decision gate (addendum §2.3)
    decision = "UNKNOWN"
    if rs_stats and es_stats:
        rolling_sh = rs_stats["avg_oos_sharpe"]
        bias = abs(diff["rolling_minus_expanding_sharpe"])
        if rolling_sh >= 0.5 and bias < 0.2:
            decision = "PASS — rolling 与 expanding 一致, 真实 OOS 合格"
        elif rolling_sh >= 0.4 and bias < 0.5:
            decision = "REVIEW — rolling 与 expanding 偏差中等, 评估 per-window 拟合"
        else:
            decision = "FAIL — rolling 显著低于 expanding, 真实 OOS 弱"

    return {
        "rolling": rs_stats,
        "expanding": es_stats,
        "diff": diff,
        "decision": decision,
    }


def main():
    parser = argparse.ArgumentParser(
        description="M1 强化: expanding + rolling 双向 walk-forward"
    )
    parser.add_argument("--quick", action="store_true", help="缩小 grid (单 cell)")
    parser.add_argument("--train-months", type=int, default=MIN_TRAIN_MONTHS)
    parser.add_argument("--step-months", type=int, default=STEP_MONTHS)
    args = parser.parse_args()

    t0 = time.time()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"w1v3_rolling_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  M1 强化: expanding + rolling 双向 walk-forward")
    print(f"  Train={args.train_months}m Test={TEST_MONTHS}m Step={args.step_months}m")
    print(
        f"  Grid: {len(GRID_N)}x{len(GRID_K)}x{len(GRID_R)}x{len(GRID_W_EPS)} = "
        f"{len(GRID_N) * len(GRID_K) * len(GRID_R) * len(GRID_W_EPS)} cells/window"
    )
    print("=" * 60)

    wf_mod = _load_wf_module()
    v2_mod = _load_v2_module()
    data = (
        _compute_diffs(vf=v2_mod)
        if False
        else _compute_diffs(v1_mod=None, v2_mod=v2_mod)
    )

    param_grid = make_param_grid()
    if args.quick:
        param_grid = param_grid[:1]
        print(f"  [QUICK MODE] param_grid reduced to {len(param_grid)}")

    # Expanding windows (v3 M1 原行为)
    print("\n[2/5] Generating expanding windows...")
    exp_windows = wf_mod.expanding_windows(
        start=START,
        end=END,
        test_months=TEST_MONTHS,
        purge_days=PURGE_DAYS,
        min_train_months=EXPANDING_MIN_TRAIN,
    )
    print(f"  Expanding: {len(exp_windows)} windows")

    # Rolling windows (新增)
    print("\n[3/5] Generating rolling windows...")
    roll_windows = rolling_windows(
        start=START,
        end=END,
        train_months=args.train_months,
        test_months=TEST_MONTHS,
        step_months=args.step_months,
        purge_days=PURGE_DAYS,
    )
    print(f"  Rolling: {len(roll_windows)} windows")

    all_windows = exp_windows + roll_windows
    print(
        f"  Total: {len(all_windows)} windows ({len(exp_windows)} exp + {len(roll_windows)} roll)"
    )

    print(
        f"\n[4/5] Running walk-forward ({len(param_grid)} cells x {len(all_windows)} windows)..."
    )
    wf_results = wf_mod.run_walkforward(
        windows=all_windows,
        close_l1=data["close_l1"],
        close_stock=data["close_stock"],
        adv20=data["adv20"],
        returns=data["returns"],
        stock_factors=data["stock_factors"],
        stock_to_l1=data["stock_to_l1"],
        composite_3f=data["composite_3f"],
        money_flow_strength=data["money_flow_strength"],
        dmi_panel=data["dmi_panel"],
        variant_name=VARIANT,
        param_grid=param_grid,
        use_market_gate=USE_MARKET_GATE,
    )

    print("\n[5/5] Analyzing...")
    summary = _analyze_rolling(wf_results)

    result = {
        "run_id": run_id,
        "variant": VARIANT,
        "use_market_gate": USE_MARKET_GATE,
        "param_grid_size": len(param_grid),
        "n_expanding": len(exp_windows),
        "n_rolling": len(roll_windows),
        "rolling_train_months": args.train_months,
        "rolling_step_months": args.step_months,
        "expanding_summary": summary.get("expanding"),
        "rolling_summary": summary.get("rolling"),
        "diff": summary.get("diff"),
        "decision": summary.get("decision"),
        "wf_results": [
            {k: v for k, v in r.items() if k != "best_params" or True}
            for r in wf_results
        ],
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_w1_v3_n_sensitivity_wf.py",
        "command": f"uv run python3 scripts/research/industry_w1_v3_n_sensitivity_wf.py "
        f"{'--quick' if args.quick else ''}",
        "exit_code": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": time.time() - t0,
        "decision": summary.get("decision"),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    report = _build_report(result, wf_results)
    with open(out_dir / "report.md", "w") as f:
        f.write(report)

    print(f"\n{'=' * 60}")
    print(f"  Decision: {summary.get('decision')}")
    if summary.get("rolling") and summary.get("expanding"):
        print(f"  Expanding avg Sh: {summary['expanding']['avg_oos_sharpe']:.3f}")
        print(f"  Rolling   avg Sh: {summary['rolling']['avg_oos_sharpe']:.3f}")
        print(f"  Diff: {summary['diff']['rolling_minus_expanding_sharpe']:+.3f}")
    print(f"  Output: {out_dir}")
    print(f"  Wall time: {time.time() - t0:.1f}s")
    print("=" * 60)


def _build_report(r: dict, wf_results: list[dict]) -> str:
    lines = [
        "# M1 强化: Expanding + Rolling 双向 Walk-Forward 对照",
        "",
        f"**Run ID**: {r['run_id']}  ",
        f"**Variant**: {r['variant']}  ",
        f"**Use market gate**: {r['use_market_gate']}  ",
        f"**Rolling config**: train={r['rolling_train_months']}m, step={r['rolling_step_months']}m  ",
        f"**Param grid size**: {r['param_grid_size']} cells/window  ",
        f"**Expanding windows**: {r['n_expanding']}  ",
        f"**Rolling windows**: {r['n_rolling']}",
        "",
        "## 1. 决策汇总",
        "",
        f"**判定**: {r['decision']}",
        "",
        "## 2. Expanding vs Rolling 对比",
        "",
        "| 维度 | Expanding | Rolling |",
        "|---|---:|---:|",
    ]
    e = r.get("expanding_summary") or {}
    roll = r.get("rolling_summary") or {}
    rows = [
        ("窗口数", e.get("n_windows", "-"), roll.get("n_windows", "-")),
        (
            "avg OOS Sharpe",
            f"{e.get('avg_oos_sharpe', 0):.3f}",
            f"{roll.get('avg_oos_sharpe', 0):.3f}",
        ),
        (
            "median OOS Sharpe",
            f"{e.get('median_oos_sharpe', 0):.3f}",
            f"{roll.get('median_oos_sharpe', 0):.3f}",
        ),
        (
            "min OOS Sharpe",
            f"{e.get('min_oos_sharpe', 0):.3f}",
            f"{roll.get('min_oos_sharpe', 0):.3f}",
        ),
        (
            "max OOS Sharpe",
            f"{e.get('max_oos_sharpe', 0):.3f}",
            f"{roll.get('max_oos_sharpe', 0):.3f}",
        ),
        (
            "OOS Sharpe std",
            f"{e.get('oos_sharpe_std', 0):.3f}",
            f"{roll.get('oos_sharpe_std', 0):.3f}",
        ),
        (
            "avg OOS AR",
            f"{e.get('avg_oos_ar', 0):+.3%}",
            f"{roll.get('avg_oos_ar', 0):+.3%}",
        ),
        (
            "avg OOS MDD",
            f"{e.get('avg_oos_mdd', 0):.3%}",
            f"{roll.get('avg_oos_mdd', 0):.3%}",
        ),
    ]
    for label, ev, rv in rows:
        lines.append(f"| {label} | {ev} | {rv} |")
    lines.append("")

    if r.get("diff"):
        lines += [
            f"**Rolling - Expanding (avg Sh)**: "
            f"{r['diff']['rolling_minus_expanding_sharpe']:+.3f}",
            "",
        ]

    lines += [
        "## 3. 逐窗口明细",
        "",
        "| 窗口 | 类别 | Train→ | Test→ | Best Params | Tr Sh | Te Sh | AR | MDD |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r2 in wf_results:
        tid = r2["train_start"][:7] + "->" + r2["train_end"][:7]
        tsid = r2["test_start"][:7] + "->" + r2["test_end"][:7]
        cat = "Exp" if r2["window_id"].startswith("w") else "Roll"
        if r2["status"] != "ok":
            lines.append(
                f"| {r2['window_id']} | {cat} | {tid} | {tsid} | - | - | - | - | - |"
            )
        else:
            bp = r2["best_params"]
            ps = f"N={bp['n_industries']} K={bp['top_k_per_industry']} R={bp['rebal_days']} w={bp['w_eps']:.1f}"
            lines.append(
                f"| {r2['window_id']} | {cat} | {tid} | {tsid} | {ps} | "
                f"{r2['train_sharpe']:.3f} | {r2['test_sharpe']:.3f} | "
                f"{r2['test_ar']:+.2%} | {r2['test_mdd']:.2%} |"
            )
    lines.append("")

    lines += [
        "## 4. 决策门 (addendum §2.3)",
        "",
        "- PASS: rolling avg Sh >= 0.5 AND |rolling - expanding| < 0.2",
        "- REVIEW: 0.4 <= rolling < 0.5 OR 0.2 <= |偏差| < 0.5",
        "- FAIL: rolling < 0.4 OR |偏差| >= 0.5",
        "",
        "## 5. 红条",
        "",
        "- 不允许在跑出 OOS 后调参数范围 / 数据范围 / 决策门门槛",
        "- M8 locked OOS 与本脚本结果独立, 不混合",
        "- 不允许把 rolling 结果写回 v3 M1 expanding 报告 (防新一轮窥探)",
        "",
        "**Wall time**: 见 manifest.json",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
