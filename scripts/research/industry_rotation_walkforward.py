#!/usr/bin/env python3
"""W1: True Walk-Forward 复核 — 行业轮动策略。

修复了原 grid search 的数据窥探问题：
  原流程：全周期选参 → 报告 OOS 表现 → 循环论证
  新流程：每窗口 train 选参 → 冻结 → test 一次性验证

使用 expanding windows + 5d purge，9 个窗口，每窗 6 个月 test。

用法:
    uv run python3 scripts/research/industry_rotation_walkforward.py

输出:
    data_cache/temp/research/industry_wf_<run_id>/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

sys.path.insert(
    0,
    str(
        Path(__file__).parent.parent
        / "docs"
        / "research"
        / "industry_rotation_research"
    ),
)
from industry_multi_factor_ic import (
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)

warnings.filterwarnings("ignore")

# ── 配置 ──
START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP = 0.0005
ONE_WAY_COST = COMM + SLIP + STAMP
TWO_WAY_COST = 2 * ONE_WAY_COST
OUT_ROOT = Path("data_cache/temp/research")

# ── 导入研究脚本 ──
RESEARCH_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "research"
    / "industry_rotation_research"
)
_v2_path = RESEARCH_DIR / "01_industry_rotation_v2.py"
_spec = importlib.util.spec_from_file_location("ir_v2", _v2_path)
_v2_mod = importlib.util.module_from_spec(_spec)
sys.modules["ir_v2"] = _v2_mod
_spec.loader.exec_module(_v2_mod)

backtest_strategy = _v2_mod.backtest_strategy
compute_metrics = _v2_mod.compute_metrics
compute_money_flow_strength = _v2_mod.compute_money_flow_strength
compute_dmi_panel = _v2_mod.compute_dmi_panel
load_stock_l1_mapping = _v2_mod.load_stock_l1_mapping
load_market_data = _v2_mod.load_market_data
load_stock_factors = _v2_mod.load_stock_factors
compute_industry_index = _v2_mod.compute_industry_index
compute_industry_volume = _v2_mod.compute_industry_volume
compute_industry_change_pct = _v2_mod.compute_industry_change_pct


# ═════════════════════════════════════════════════════════════════════════
#  Expanding Windows
# ═════════════════════════════════════════════════════════════════════════


def expanding_windows(
    start: str = "2020-01-01",
    end: str = "2026-06-30",
    test_months: int = 6,
    purge_days: int = 10,
    min_train_months: int = 24,
) -> list[dict]:
    """Generate expanding walk-forward windows with purge gap.

    Each window: train accumulates, test = 6-month consecutive slice.
    purge_days isolates train/test boundary to prevent factor lag leakage.
    """
    train_start = pd.Timestamp(start)
    current = train_start + pd.DateOffset(months=min_train_months)
    end_ts = pd.Timestamp(end)

    windows = []
    wi = 0
    while current + pd.DateOffset(months=test_months) <= end_ts:
        test_start = current
        test_end = current + pd.DateOffset(months=test_months) - pd.DateOffset(days=1)
        train_end = test_start - pd.DateOffset(days=purge_days + 1)
        if train_end <= train_start:
            current = test_end + pd.DateOffset(days=1)
            continue
        wi += 1
        windows.append(
            {
                "train_start": str(train_start.date()),
                "train_end": str(train_end.date()),
                "test_start": str(test_start.date()),
                "test_end": str(test_end.date()),
                "window_id": f"w{wi:02d}",
            }
        )
        current = test_end + pd.DateOffset(days=1)
    return windows


# ═════════════════════════════════════════════════════════════════════════
#  Grid Search (train-only)
# ═════════════════════════════════════════════════════════════════════════


def grid_search_in_window(
    train_start: str,
    train_end: str,
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    adv20: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    composite_3f: pd.DataFrame,
    money_flow_strength,
    dmi_panel,
    variant_name: str,
    param_grid: list[dict],
    use_market_gate: bool = False,
) -> dict | None:
    """Grid search on train-only data, return best params and train metrics."""
    best = None
    best_sharpe = -999.0

    for params in param_grid:
        result = backtest_strategy(
            close_l1=close_l1.loc[train_start:train_end],
            close_stock=close_stock.loc[train_start:train_end],
            adv20=adv20.loc[train_start:train_end],
            returns=returns.loc[train_start:train_end],
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            variant_name=variant_name,
            composite_3f=composite_3f.loc[train_start:train_end],
            money_flow_strength=(
                money_flow_strength.loc[train_start:train_end]
                if money_flow_strength is not None
                else None
            ),
            dmi_panel=(
                dmi_panel.loc[train_start:train_end] if dmi_panel is not None else None
            ),
            n_industries=params["n_industries"],
            top_k_per_industry=params["top_k_per_industry"],
            rebal_days=params["rebal_days"],
            w_eps=params["w_eps"],
            w_rev=1.0 - params["w_eps"],
            use_market_gate=use_market_gate,
        )
        sharpe = result.get("sharpe", 0.0)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best = {
                "params": params,
                "train_sharpe": result["sharpe"],
                "train_ar": result["ann_ret"],
                "train_mdd": result["mdd"],
                "train_win_rate": result["win_rate"],
                "train_n_days": result["n_days"],
            }

    return best


# ═════════════════════════════════════════════════════════════════════════
#  Walk-Forward Main Loop
# ═════════════════════════════════════════════════════════════════════════


def run_walkforward(
    windows: list[dict],
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    adv20: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    composite_3f: pd.DataFrame,
    money_flow_strength,
    dmi_panel,
    variant_name: str,
    param_grid: list[dict],
    use_market_gate: bool = False,
) -> list[dict]:
    """Execute walk-forward: per-window grid search on train, test on unseen."""
    wf_results = []
    for _wi, w in enumerate(windows):
        print(
            f"\n  Window {w['window_id']}: train={w['train_start']}->{w['train_end']}  "
            f"test={w['test_start']}->{w['test_end']}",
            flush=True,
        )

        # Step 1: Grid search on train
        t0 = time.time()
        best = grid_search_in_window(
            train_start=w["train_start"],
            train_end=w["train_end"],
            close_l1=close_l1,
            close_stock=close_stock,
            adv20=adv20,
            returns=returns,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            composite_3f=composite_3f,
            money_flow_strength=money_flow_strength,
            dmi_panel=dmi_panel,
            variant_name=variant_name,
            param_grid=param_grid,
            use_market_gate=use_market_gate,
        )
        train_time = time.time() - t0

        if best is None:
            print("    SKIP: all combos returned empty")
            wf_results.append(
                {
                    **w,
                    "best_params": None,
                    "train_sharpe": None,
                    "test_sharpe": None,
                    "test_ar": None,
                    "test_mdd": None,
                    "status": "failed_grid_search",
                }
            )
            continue

        print(
            f"    Train best: {best['params']}  Sh={best['train_sharpe']:.3f}  "
            f"({train_time:.1f}s)"
        )

        # Step 2: Test on unseen
        t0 = time.time()
        bp = best["params"]
        test_result = backtest_strategy(
            close_l1=close_l1.loc[w["test_start"] : w["test_end"]],
            close_stock=close_stock.loc[w["test_start"] : w["test_end"]],
            adv20=adv20.loc[w["test_start"] : w["test_end"]],
            returns=returns.loc[w["test_start"] : w["test_end"]],
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            variant_name=variant_name,
            composite_3f=composite_3f.loc[w["test_start"] : w["test_end"]],
            money_flow_strength=(
                money_flow_strength.loc[w["test_start"] : w["test_end"]]
                if money_flow_strength is not None
                else None
            ),
            dmi_panel=(
                dmi_panel.loc[w["test_start"] : w["test_end"]]
                if dmi_panel is not None
                else None
            ),
            n_industries=bp["n_industries"],
            top_k_per_industry=bp["top_k_per_industry"],
            rebal_days=bp["rebal_days"],
            w_eps=bp["w_eps"],
            w_rev=1.0 - bp["w_eps"],
            use_market_gate=use_market_gate,
        )
        test_sharpe = test_result.get("sharpe", 0.0)

        print(
            f"    Test:  Sh={test_sharpe:.3f}  AR={test_result['ann_ret']:+.2%}  "
            f"MDD={test_result['mdd']:.2%}  ({time.time() - t0:.1f}s)"
        )

        wf_results.append(
            {
                **w,
                "best_params": best["params"],
                "train_sharpe": best["train_sharpe"],
                "train_ar": best["train_ar"],
                "train_mdd": best["train_mdd"],
                "test_sharpe": test_sharpe,
                "test_ar": test_result["ann_ret"],
                "test_mdd": test_result["mdd"],
                "test_win_rate": test_result["win_rate"],
                "status": "ok",
            }
        )

    return wf_results


# ═════════════════════════════════════════════════════════════════════════
#  Analysis
# ═════════════════════════════════════════════════════════════════════════


def analyze_walkforward(wf_results: list[dict]) -> dict:
    """Compute walk-forward summary metrics."""
    ok = [r for r in wf_results if r["status"] == "ok"]
    if not ok:
        return {
            "error": "no successful windows",
            "n_windows": len(wf_results),
            "n_ok": 0,
        }

    sharpe_list = [r["test_sharpe"] for r in ok]
    ar_list = [r["test_ar"] for r in ok]

    avg_oos_sharpe = float(np.mean(sharpe_list))
    oos_sharpe_std = float(np.std(sharpe_list))
    avg_oos_ar = float(np.mean(ar_list))

    is_sharpes = [r["train_sharpe"] for r in ok]
    sharpe_drop = float(np.mean(is_sharpes)) - avg_oos_sharpe if is_sharpes else 0.0

    stability = sum(1 for s in sharpe_list if s > 0) / len(sharpe_list)

    param_keys = ["n_industries", "top_k_per_industry", "rebal_days", "w_eps"]
    param_modes = {}
    for k in param_keys:
        vals = [r["best_params"][k] for r in ok if r["best_params"] is not None]
        if vals:
            param_modes[k] = Counter(vals).most_common(1)[0]

    best_overall_params = {k: v[0] for k, v in param_modes.items()}

    if avg_oos_sharpe > 0.5 and stability > 0.70:
        decision = "PASS — 策略通过 OOS 验证，进入 W2 锁定"
    elif avg_oos_sharpe > 0.5 and stability <= 0.70:
        decision = "CONDITIONAL — OOS Sharpe 合格但稳定性差，建议 regime 条件化"
    elif avg_oos_sharpe > 0.3:
        decision = "WEAK — OOS Sharpe 偏低，建议缩小仓位或仅保留行业层"
    else:
        decision = "FAIL — 策略在真正 OOS 上不成立，建议退回研究阶段"

    return {
        "n_windows": len(wf_results),
        "n_ok": len(ok),
        "avg_oos_sharpe": round(avg_oos_sharpe, 4),
        "oos_sharpe_std": round(oos_sharpe_std, 4),
        "avg_oos_ar": round(avg_oos_ar, 4),
        "sharpe_drop": round(sharpe_drop, 4),
        "stability": round(stability, 4),
        "param_stability": param_modes,
        "best_overall_params": best_overall_params,
        "decision": decision,
    }


# ═════════════════════════════════════════════════════════════════════════
#  Report
# ═════════════════════════════════════════════════════════════════════════


def write_wf_report(
    out_dir: Path,
    summary: dict,
    wf_results: list[dict],
    variant_name: str,
    param_grid_size: int,
) -> None:
    lines = []
    lines.append(f"# Walk-Forward 复核: {variant_name}")
    lines.append("")
    lines.append(f"**参数空间**: {param_grid_size} 组合/窗口")
    lines.append(
        f"**生成时间**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    lines.append("")

    lines.append("## 汇总判定")
    lines.append("")
    lines.append(f"**决策**: {summary['decision']}")
    lines.append("")

    lines.append("| 指标 | 值 | 判准 |")
    lines.append("|---|---|")
    lines.append(f"| avg_oos_sharpe | {summary['avg_oos_sharpe']:.3f} | > 0.5 可用 |")
    lines.append(f"| oos_sharpe_std | {summary['oos_sharpe_std']:.3f} | < 0.5 优秀 |")
    lines.append(f"| sharpe_drop | {summary['sharpe_drop']:.3f} | < 0.5 不过拟合 |")
    lines.append(f"| stability | {summary['stability']:.1%} | > 70% 稳定 |")
    lines.append(f"| 有效窗口 | {summary['n_ok']}/{summary['n_windows']} |")
    lines.append("")

    lines.append("## 参数稳定性")
    for k, (val, cnt) in summary.get("param_stability", {}).items():
        lines.append(f"- **{k}**: mode={val} ({cnt}/{summary['n_ok']} 窗口)")
    lines.append("")

    lines.append("## 逐窗口")
    lines.append("| 窗口 | Train→ | Test→ | Best Params | Tr Sh | Te Sh | AR | MDD |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for r in wf_results:
        tid = r["train_start"][:7] + "->" + r["train_end"][:7]
        tsid = r["test_start"][:7] + "->" + r["test_end"][:7]
        if r["status"] != "ok":
            lines.append(f"| {r['window_id']} | {tid} | {tsid} | - | - | - | - | - |")
        else:
            bp = r["best_params"]
            ps = f"N={bp['n_industries']} K={bp['top_k_per_industry']} R={bp['rebal_days']} w={bp['w_eps']:.1f}"
            lines.append(
                f"| {r['window_id']} | {tid} | {tsid} | {ps} | "
                f"{r['train_sharpe']:.3f} | {r['test_sharpe']:.3f} | "
                f"{r['test_ar']:+.2%} | {r['test_mdd']:.2%} |"
            )
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines))


# ═════════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════════

# V1 frozen params (locked 2026-07-13 in config/strategies/industry_rotation_v1.yaml)
# Used by --fixed-params to skip grid search (avoids OOS leakage — feedback W1 R1).
V1_FROZEN_PARAMS = {
    "n_industries": 4,
    "top_k_per_industry": 5,
    "rebal_days": 10,
    "w_eps": 0.5,
}


def main():
    parser = argparse.ArgumentParser(
        description="W1: Walk-Forward 复核 — 行业轮动策略 (N_eps_dmi)"
    )
    parser.add_argument(
        "--use-market-gate",
        action="store_true",
        help="启用 regime gate: skip rebal when market breadth < 25%% or vol > 2.5x baseline",
    )
    parser.add_argument(
        "--fixed-params",
        action="store_true",
        help="Skip grid search; use V1 frozen params for all 8 windows (true OOS).",
    )
    parser.add_argument(
        "--window-idx",
        type=int,
        default=None,
        help="Run only the Nth (0-indexed) walk-forward window; output goes to _wN suffix.",
    )
    args = parser.parse_args()

    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"industry_wf_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  W1: Walk-Forward 复核 — 行业轮动策略 (N_eps_dmi)")
    if args.use_market_gate:
        print("  [FLAG] regime gate ON")
    if args.fixed_params:
        print(f"  [FLAG] fixed V1 params (no grid search): {V1_FROZEN_PARAMS}")
    if args.window_idx is not None:
        print(f"  [FLAG] single window mode (idx={args.window_idx})")
    print("=" * 60)

    con = duckdb.connect()

    print("\n[1/6] 加载行业数据...")
    panels = load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    print(f"  L1: {close_l1_2020.shape[1]} 行业, {close_l1_2020.shape[0]} 日")

    print("\n[2/6] 加载行情 + 映射...")
    stock_to_l1 = load_stock_l1_mapping()
    cache = FactorCache()
    mkt = load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]
    print(
        f"  个股: {close_stock.shape[1]}, {close_stock.index[0].date()} -> {close_stock.index[-1].date()}"
    )

    print("\n[3/6] 因子...")
    stock_factors = load_stock_factors(cache)
    prosperity = load_prosperity_l1(con)

    # Merge indices
    print("  合并行业指数...")
    close_l1_self = compute_industry_index(close_stock, volume_stock, stock_to_l1, 5)
    volume_l1_self = compute_industry_volume(volume_stock, stock_to_l1, 5)
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = compute_industry_change_pct(close_l1)
    print(
        f"  {close_l1.shape}, {close_l1.index[0].date()} -> {close_l1.index[-1].date()}"
    )

    print("\n[4/6] composite_3f...")
    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    composite_3f = (
        zscore_cross_section(momentum_60d)
        - zscore_cross_section(crowding_davol)
        + 0.5 * zscore_cross_section(prosperity)
    )
    print(f"  {composite_3f.shape}")

    print("\n[5/6] 个股因子...")
    t1 = time.time()
    money_flow_strength = compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    print(f"  MFS: {money_flow_strength.shape} ({time.time() - t1:.1f}s)")
    t1 = time.time()
    dmi_panel = compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    print(f"  DMI: {dmi_panel.shape} ({time.time() - t1:.1f}s)")

    # ── Walk-Forward ──
    print("\n[6/6] Walk-Forward...")

    if args.fixed_params:
        param_grid = [V1_FROZEN_PARAMS]
        print(f"  Using frozen V1 params (skip grid search): {param_grid}")
    else:
        param_grid = [
            {"n_industries": n, "top_k_per_industry": k, "rebal_days": r, "w_eps": w}
            for n in [2, 3, 4]
            for k in [3, 5, 10]
            for r in [10, 20]
            for w in [0.2, 0.3, 0.5]
        ]

    windows = expanding_windows(
        start=START, end=END, test_months=6, purge_days=10, min_train_months=24
    )
    print(
        f"  Windows: {len(windows)}, Params: {len(param_grid)}, Total: {len(windows) * len(param_grid)} backtests"
    )
    if args.window_idx is not None:
        if 0 <= args.window_idx < len(windows):
            windows = [windows[args.window_idx]]
            print(f"  [SINGLE-WINDOW] Running window {args.window_idx}: {windows[0]}")
        else:
            print(
                f"  ERROR: --window-idx {args.window_idx} out of range [0, {len(windows)})"
            )
            sys.exit(1)
    for w in windows:
        print(
            f"    {w['window_id']}: train={w['train_start']}->{w['train_end']}  test={w['test_start']}->{w['test_end']}"
        )

    variant_name = "N_eps_dmi"
    wf_results = run_walkforward(
        windows=windows,
        close_l1=close_l1,
        close_stock=close_stock,
        adv20=adv20,
        returns=returns,
        stock_factors=stock_factors,
        stock_to_l1=stock_to_l1,
        composite_3f=composite_3f,
        money_flow_strength=money_flow_strength,
        dmi_panel=dmi_panel,
        variant_name=variant_name,
        param_grid=param_grid,
        use_market_gate=args.use_market_gate,
    )

    summary = analyze_walkforward(wf_results)
    print(f"\n{'=' * 60}")
    print(f"  决策: {summary['decision']}")
    print(
        f"  OOS Sharpe: {summary['avg_oos_sharpe']:.3f} ± {summary['oos_sharpe_std']:.3f}"
    )
    print(f"  Sharpe Drop: {summary['sharpe_drop']:.3f}")
    print(f"  Stability: {summary['stability']:.1%}")
    print(f"  Best Params: {summary.get('best_overall_params', {})}")
    print(f"  Total: {time.time() - t0:.1f}s")

    write_wf_report(out_dir, summary, wf_results, variant_name, len(param_grid))

    result_json = {
        "run_id": run_id,
        "variant": variant_name,
        "param_grid_size": len(param_grid),
        "summary": summary,
        "windows": [{k: v for k, v in r.items()} for r in wf_results],
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False, default=str)
    )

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
        "script": "scripts/research/industry_rotation_walkforward.py",
        "start": START,
        "end": END,
        "variant": variant_name,
        "n_windows": len(windows),
        "param_grid_size": len(param_grid),
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Single-window mode: rename output for clarity
    if args.window_idx is not None:
        suffix_dir = out_dir.parent / f"{out_dir.name}_w{args.window_idx:02d}"
        suffix_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["result.json", "report.md", "manifest.json"]:
            src = out_dir / fname
            if src.exists():
                src.rename(suffix_dir / fname)
        out_dir = suffix_dir
    print(f"\n  输出: {out_dir}")


if __name__ == "__main__":
    main()
