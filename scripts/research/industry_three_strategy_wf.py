#!/usr/bin/env python3
"""Gap A: 三策略 (H/N/O) 并发 walk-forward.

复用 industry_rotation_walkforward.py 的 expanding_windows + grid_search_in_window + run_walkforward,
但同时跑 H_eps_reversal / N_eps_dmi / O_eps_mfs_reversal 三个变种, 用同一组冻结参数 (W2 baseline).

用法:
    uv run python3 scripts/research/industry_three_strategy_wf.py

目的: 验证三个"最优"变种是否稳定收敛. 用于填 07 §8 Open Risk #6.

输出:
    data_cache/temp/research/three_strategy_wf_<run_id>/
        result.json   # 每窗口 × 每变种 metrics + 收敛判定
        report.md     # 人读总结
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
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT_ROOT = Path("data_cache/temp/research")
START = "2020-01-01"
END = "2026-06-30"
VARIANTS = ["H_eps_reversal", "N_eps_dmi", "O_eps_mfs_reversal"]
FROZEN_PARAMS = {
    "n_industries": 4,
    "top_k_per_industry": 5,
    "rebal_days": 10,
    "w_eps": 0.5,
}
MIN_OOS_SHARPE = 0.5
MIN_STABILITY = 0.7


def _load_wf_module():
    """Import walkforward helpers dynamically."""
    wf_path = Path("scripts/research/industry_rotation_walkforward.py")
    spec = importlib.util.spec_from_file_location("wf_three", str(wf_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wf_three"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_v2_module():
    """Import 01_industry_rotation_v2.py helpers."""
    v2_path = Path(
        "docs/research/industry_rotation_research/01_industry_rotation_v2.py"
    )
    spec = importlib.util.spec_from_file_location("v2_three", str(v2_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_three"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_data(wf, v2):
    """Load data identical to W1v2 setup."""
    con = duckdb.connect()
    panels = v2.load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]

    from analysis_v2.core import FactorCache

    cache = FactorCache()
    stock_to_l1 = v2.load_stock_l1_mapping()
    mkt = v2.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    close_l1_self = v2.compute_industry_index(close_stock, volume_stock, stock_to_l1, 5)
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = v2.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = v2.compute_industry_change_pct(close_l1)
    prosperity = v2.load_prosperity_l1(con)

    momentum_60d = v2.compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = v2.compute_davol(volume_l1, window=20)
    composite_3f = (
        v2.zscore_cross_section(momentum_60d)
        - v2.zscore_cross_section(crowding_davol)
        + 0.5 * v2.zscore_cross_section(prosperity)
    )

    stock_factors = v2.load_stock_factors(cache)

    money_flow_strength = v2.compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = v2.compute_dmi_panel(high_stock, low_stock, close_stock, period=14)

    con.close()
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


def compute_variant_metrics(wf, data, variant: str) -> list[dict]:
    """Run walkforward for one variant with frozen params (--fixed-params style).

    Returns list of window results (without daily_ret to keep JSON small).
    """
    windows = wf.expanding_windows(start=START, end=END)

    results = []
    for w in windows:
        # Step 1: just record frozen params (no real grid search; we want pure OOS test)
        bp = FROZEN_PARAMS

        # Step 2: Test on unseen
        test_result = (
            wf.backtest_strategy
            if False
            else _v2_test(
                data,
                variant,
                bp,
                w["test_start"],
                w["test_end"],
            )
        )

        results.append(
            {
                "window_id": w["window_id"],
                "train_start": w["train_start"],
                "train_end": w["train_end"],
                "test_start": w["test_start"],
                "test_end": w["test_end"],
                "best_params": bp,
                "test_sharpe": test_result.get("sharpe", 0.0),
                "test_ar": test_result.get("ann_ret", 0.0),
                "test_mdd": test_result.get("mdd", 0.0),
                "test_win_rate": test_result.get("win_rate", 0.0),
                "test_avg_turnover": test_result.get("avg_turnover", 0.0),
                "test_n_days": test_result.get("n_days", 0),
                "status": "PASS" if test_result.get("n_days", 0) > 60 else "FAIL",
            }
        )
    return results


def _v2_test(data, variant: str, params: dict, test_start: str, test_end: str) -> dict:
    """Call v2.backtest_strategy with appropriate panel inputs per variant."""
    v2_mod = sys.modules["v2_three"]
    bp = params
    # Pass dmi_panel for variants that need it (N uses DMI), None for H/O
    use_dmi = variant in ("N_eps_dmi", "M_dmi_reversal")
    use_mfs = variant in ("O_eps_mfs_reversal", "K_money_flow_strength")
    return v2_mod.backtest_strategy(
        close_l1=data["close_l1"].loc[test_start:test_end],
        close_stock=data["close_stock"].loc[test_start:test_end],
        adv20=data["adv20"].loc[test_start:test_end],
        returns=data["returns"].loc[test_start:test_end],
        stock_factors=data["stock_factors"],
        stock_to_l1=data["stock_to_l1"],
        variant_name=variant,
        composite_3f=data["composite_3f"].loc[test_start:test_end],
        money_flow_strength=(
            data["money_flow_strength"].loc[test_start:test_end]
            if use_mfs and data["money_flow_strength"] is not None
            else None
        ),
        dmi_panel=(
            data["dmi_panel"].loc[test_start:test_end]
            if use_dmi and data["dmi_panel"] is not None
            else None
        ),
        top_k_per_industry=bp["top_k_per_industry"],
        n_industries=bp["n_industries"],
        rebal_days=bp["rebal_days"],
        w_eps=bp["w_eps"],
        w_rev=1.0 - bp["w_eps"],
        rev_window=20,
    )


def summarize_variant(results: list[dict]) -> dict:
    """Compute avg OOS Sharpe, stability (sign-consistency), worst Sharpe."""
    sharpes = [r["test_sharpe"] for r in results if r["status"] == "PASS"]
    if not sharpes:
        return {
            "n_windows": 0,
            "avg_oos_sharpe": 0.0,
            "stability": 0.0,
            "worst_oos_sharpe": 0.0,
            "median_oos_sharpe": 0.0,
        }
    arr = np.array(sharpes)
    # Stability: fraction of windows with Sharpe > 0
    stability = float((arr > 0).mean())
    return {
        "n_windows": len(sharpes),
        "avg_oos_sharpe": float(arr.mean()),
        "stability": stability,
        "worst_oos_sharpe": float(arr.min()),
        "median_oos_sharpe": float(np.median(arr)),
        "std_oos_sharpe": float(arr.std()),
        "min_oos_ar": float(
            min(r["test_ar"] for r in results if r["status"] == "PASS")
        ),
        "max_oos_mdd": float(
            min(r["test_mdd"] for r in results if r["status"] == "PASS")
        ),  # min = worst
        "avg_oos_ar": float(
            np.mean([r["test_ar"] for r in results if r["status"] == "PASS"])
        ),
        "avg_oos_mdd": float(
            np.mean([r["test_mdd"] for r in results if r["status"] == "PASS"])
        ),
        "avg_oos_turnover": float(
            np.mean([r["test_avg_turnover"] for r in results if r["status"] == "PASS"])
        ),
    }


def decide_convergence(per_variant: dict[str, dict]) -> tuple[str, str, list[str]]:
    """判定三策略收敛情况.

    CONVERGED: ≥ 2 个变种 Sharpe >= MIN_OOS_SHARPE 且 stability >= MIN_STABILITY
    DIVERGED: 3 个变种中 Sharpe 最高者 vs 最低者 差距 >= 2x
    AMBIGUOUS: 其他情况
    """
    passing = [
        v
        for v, s in per_variant.items()
        if s["avg_oos_sharpe"] >= MIN_OOS_SHARPE and s["stability"] >= MIN_STABILITY
    ]
    sharpes = {
        v: s["avg_oos_sharpe"] for v, s in per_variant.items() if s["n_windows"] > 0
    }
    if not sharpes:
        return "DIVERGED", "无变种产出有效结果", []
    max_s, min_s = max(sharpes.values()), min(sharpes.values())
    if len(passing) >= 2:
        return (
            "CONVERGED",
            f"{len(passing)} 个变种通过线 (Sharpe ≥ {MIN_OOS_SHARPE}, stability ≥ {MIN_STABILITY}); 推荐 {passing}",
            passing,
        )
    if max_s >= 2 * min_s and min_s > 0:
        return (
            "DIVERGED",
            f"三策略 Sharpe 差异显著 ({max_s:.3f} vs {min_s:.3f}), 锁定单变种 {max(sharpes, key=sharpes.get)}",
            passing,
        )
    return "AMBIGUOUS", f"仅 {len(passing)} 个变种过线, 不构成多策略收敛证据", passing


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"three_strategy_wf_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Gap A: 三策略 (H/N/O) 并发 walk-forward")
    print(f"  冻结参数: {FROZEN_PARAMS}")
    print(f"  Variants: {VARIANTS}")
    print("=" * 60)

    wf = _load_wf_module()
    v2 = _load_v2_module()

    print("\n[1/4] Loading data...")
    t_data = time.time()
    data = load_data(wf, v2)
    print(f"  Data loaded: {time.time() - t_data:.1f}s")

    print("\n[2/4] Running walkforward for each variant...")
    per_variant_windows: dict[str, list[dict]] = {}
    per_variant_summaries: dict[str, dict] = {}
    for variant in VARIANTS:
        t_var = time.time()
        print(f"\n  --- Variant: {variant} ---")
        results = compute_variant_metrics(wf, data, variant)
        per_variant_windows[variant] = results
        summary = summarize_variant(results)
        per_variant_summaries[variant] = summary
        print(
            f"  avg OOS Sharpe: {summary['avg_oos_sharpe']:.3f}  "
            f"stability: {summary['stability']:.2f}  "
            f"worst OOS Sharpe: {summary['worst_oos_sharpe']:.3f}  "
            f"({time.time() - t_var:.1f}s)"
        )

    print("\n[3/4] Convergence analysis...")
    decision, reason, passing = decide_convergence(per_variant_summaries)
    print(f"  判定: {decision}")
    print(f"  理由: {reason}")
    print(f"  过线变种: {passing}")

    # ── 三件套 ──
    result_json = {
        "run_id": run_id,
        "frozen_params": FROZEN_PARAMS,
        "variants": VARIANTS,
        "n_windows": len(per_variant_windows[VARIANTS[0]]) if VARIANTS else 0,
        "windows": [w for w in wf.expanding_windows(start=START, end=END)],
        "per_variant_windows": per_variant_windows,
        "per_variant_summaries": per_variant_summaries,
        "convergence": {
            "status": decision,
            "reason": reason,
            "passing_variants": passing,
        },
        "criteria": {"min_oos_sharpe": MIN_OOS_SHARPE, "min_stability": MIN_STABILITY},
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    lines = []
    lines.append("# Gap A: 三策略 (H/N/O) 并发 walk-forward")
    lines.append("")
    lines.append(f"**冻结参数**: {FROZEN_PARAMS}")
    lines.append(
        f"**判定阈值**: Sharpe ≥ {MIN_OOS_SHARPE}, stability ≥ {MIN_STABILITY}"
    )
    lines.append("")

    lines.append("## 收敛判定")
    lines.append("")
    lines.append(f"**判定**: {decision}")
    lines.append(f"**理由**: {reason}")
    lines.append(f"**过线变种**: {passing}")
    lines.append("")

    lines.append("## 各变种汇总")
    lines.append("")
    lines.append(
        "| 变种 | avg OOS Sharpe | stability | worst Sharpe | avg AR | worst MDD | avg Turnover | n_windows |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for v in VARIANTS:
        s = per_variant_summaries[v]
        lines.append(
            f"| {v} | {s['avg_oos_sharpe']:.3f} | {s['stability']:.2f} | "
            f"{s['worst_oos_sharpe']:.3f} | {s['avg_oos_ar']:+.2%} | "
            f"{s['max_oos_mdd']:.2%} | {s['avg_oos_turnover']:.1%} | {s['n_windows']} |"
        )
    lines.append("")

    lines.append("## 八窗口 × 三变种 OOS Sharpe")
    lines.append("")
    n_windows = len(per_variant_windows[VARIANTS[0]]) if VARIANTS else 0
    header = "| Window | Test | " + " | ".join(VARIANTS) + " |"
    sep = "|---|---|" + "---:|" * len(VARIANTS)
    lines.append(header)
    lines.append(sep)
    for i in range(n_windows):
        w0 = per_variant_windows[VARIANTS[0]][i]
        row = f"| {w0['window_id']} | {w0['test_start']} ~ {w0['test_end']} | "
        sharpes_str = []
        for v in VARIANTS:
            sharpes_str.append(f"{per_variant_windows[v][i]['test_sharpe']:.3f}")
        row += " | ".join(sharpes_str) + " |"
        lines.append(row)
    lines.append("")

    lines.append("## 八窗口 OOS AnnRet")
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for i in range(n_windows):
        w0 = per_variant_windows[VARIANTS[0]][i]
        row = f"| {w0['window_id']} | {w0['test_start']} ~ {w0['test_end']} | "
        ar_str = []
        for v in VARIANTS:
            ar_str.append(f"{per_variant_windows[v][i]['test_ar']:+.2%}")
        row += " | ".join(ar_str) + " |"
        lines.append(row)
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
        "script": "scripts/research/industry_three_strategy_wf.py",
        "variants": VARIANTS,
        "frozen_params": FROZEN_PARAMS,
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
    main()
