"""run_all.py — strategies/ 端到端管线

把 4 个策略（s1/s2/s3/s4）+ 单因子基线（s5）一并跑通，
4 策略对比 + 资金曲线图 + Markdown 报告 + JSON 输出。

复用 analysis_v2 的 FactorCache API（AGENTS.md 红线：禁止 pd.read_parquet 遍历）。

用法：
    uv run python3 strategies/run_all.py
    uv run python3 strategies/run_all.py --start 2024-01-01 --end 2025-12-31 --top-n 30 --hold-days 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Change to strategies dir for relative imports to work
HERE = Path(__file__).parent
os.chdir(str(HERE))
_original_dir = os.getcwd()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

# Setup matplotlib for png
import matplotlib
matplotlib.use("Agg")

# 中文字体（macOS 上常见）
from matplotlib import font_manager
for name in ["/System/Library/Fonts/PingFang.ttc", "/Library/Fonts/Songti.ttc"]:
    if Path(name).exists():
        try:
            font_manager.fontManager.addfont(name)
            break
        except Exception:
            pass

# Import strategies (after path setup)
import s1_regime_conditional
import s2_dynamic_weights
import s3_fscore_quality
import s4_low_vol_defensive
import s5_single_factor_baseline

import reporting
from backtest import equal_weight_benchmark, BacktestConfig
from data_loader import load_full_universe, compute_market_regime


STRATEGY_MODULES = [
    ("s1", s1_regime_conditional),
    ("s2", s2_dynamic_weights),
    ("s3", s3_fscore_quality),
    ("s4", s4_low_vol_defensive),
    ("s5", s5_single_factor_baseline),
]


def _run_strategy(mod, args):
    sid = mod.__name__
    print(f"\n[*] Running {sid} ...")
    t0 = time.perf_counter()
    try:
        res = mod.run(
            start=args.start, end=args.end,
            top_n=args.top_n, hold_days=args.hold_days,
            rebalance_days=args.rebalance_days,
        )
        elapsed = time.perf_counter() - t0

        # Get benchmark
        panels = res.get("forward_ret")
        bench_sharpe = 0.0
        bench_annual = 0.0
        if isinstance(panels, pd.DataFrame):
            bench_pnl = equal_weight_benchmark(panels, BacktestConfig())
            n_days = len(bench_pnl)
            if n_days > 5 and bench_pnl.std() > 0:
                bench_sharpe = float(bench_pnl.mean() / bench_pnl.std() * np.sqrt(252))
                bench_total = (1 + bench_pnl).prod() - 1
                bench_annual = float((1 + bench_total) ** (252 / n_days) - 1)

        # Extract metrics
        bt = res.get("bt")
        if bt and hasattr(bt, "metrics") and bt.metrics:
            m = bt.metrics
            tcost = m.get("total_cost", 0)
            row = {
                "sid": sid,
                "name": res.get("strategy_name", sid),
                "sharpe": m.get("sharpe_ratio", 0),
                "annual_return": m.get("annual_return", 0),
                "max_drawdown": m.get("max_drawdown", 0),
                "win_rate": m.get("win_rate", 0),
                "annual_turnover": m.get("annual_turnover", 0),
                "total_cost_bps": float(tcost * 1e4) if tcost else 0,
                "benchmark_sharpe": bench_sharpe,
                "benchmark_annual_return": bench_annual,
            }
        else:
            # s5 weird shape
            row = {
                "sid": sid,
                "name": res.get("strategy_name", sid),
                "sharpe": 0,
                "annual_return": 0,
                "max_drawdown": 0,
                "win_rate": 0,
                "annual_turnover": 0,
                "total_cost_bps": 0,
                "benchmark_sharpe": bench_sharpe,
                "benchmark_annual_return": bench_annual,
                "n_baselines": len(res.get("summary_rows", [])),
            }
        row["elapsed_seconds"] = round(elapsed, 1)
        print(f"      -> {row['name']}: Sharpe={row['sharpe']:.3f} "
              f"AnnRet={row['annual_return']:.3%} "
              f"MaxDD={row['max_drawdown']:.3%} "
              f"BenchSharpe={row['benchmark_sharpe']:.3f}")
        return res, row
    except Exception as e:
        print(f"      [!] {sid} FAILED: {e}")
        traceback.print_exc()
        return {"error": str(e), "strategy_name": sid}, {
            "sid": sid, "error": str(e), "name": sid
        }


def main():
    parser = argparse.ArgumentParser(description="Run 4 strategies + single-factor baselines on analysis_v2 data")
    parser.add_argument("--start", default="2024-01-01",
                        help="回测开始日期")
    parser.add_argument("--end", default="2025-12-31",
                        help="回测结束日期")
    parser.add_argument("--top-n", type=int, default=30,
                        help="Top N 持仓数")
    parser.add_argument("--hold-days", type=int, default=5,
                        help="持有天数（已废弃，按 rebalance-days 调仓）")
    parser.add_argument("--rebalance-days", type=int, default=5,
                        help="调仓周期（天）")
    parser.add_argument("--out-dir",type=str, default=None,
                        help="输出目录（默认 strategies/reports/<run_id>/）")
    args = parser.parse_args()

    # Setup output dir
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out_dir:
        report_dir = Path(args.out_dir) / run_id
    else:
        report_dir = HERE / "reports" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Strategies Run {run_id} ===")
    print(f"Period: {args.start} → {args.end}")
    print(f"Top-N: {args.top_n}, Rebalance: {args.rebalance_days} days")
    print(f"Output: {report_dir}")

    # Compute regime distribution
    print("\n[*] Computing market regime distribution...")
    panels = load_full_universe(args.start, args.end, columns=["close"])
    regime_labels = compute_market_regime(panels["close"])
    regime_distribution = regime_labels.value_counts().to_dict()
    print(f"    Regime distribution: {regime_distribution}")

    # Run all strategies
    results = {}
    summary_rows = []
    for sid, mod in STRATEGY_MODULES:
        res, row = _run_strategy(mod, args)
        results[sid] = res
        summary_rows.append(row)

    # Save JSON
    reporting.save_result_json(report_dir, run_id, args, summary_rows, results)
    print(f"\n[+] result.json saved")

    # Generate MD report
    md = reporting.generate_md_report(run_id, args, summary_rows, results, regime_distribution)
    (report_dir / "report.md").write_text(md, encoding="utf-8")
    print(f"[+] report.md saved")

    # Plot equity curves
    try:
        # Use s1's returns as benchmark base (or compute fresh)
        if "s1" in results and "forward_ret" in results["s1"]:
            bench_pnl = equal_weight_benchmark(results["s1"]["forward_ret"], BacktestConfig())
        else:
            # Fallback: get from market panel
            bench_pnl = panels["close"].pct_change().mean(axis=1)
            bench_pnl = bench_pnl.reindex(regime_labels.index).dropna()

        png_path = reporting.plot_equity_curves(report_dir, results, summary_rows, bench_pnl)
        print(f"[+] equity_curves.png saved")
    except Exception as e:
        print(f"[!] Plot failed: {e}")
        traceback.print_exc()

    # Print summary
    print("\n=== SUMMARY ===")
    print(f"{'ID':5} {'Name':35} {'Sharpe':>8} {'AnnRet':>9} {'MaxDD':>9} {'Bench':>8}")
    for r in summary_rows:
        if r.get("error"):
            print(f"{r['sid']:5} {r['name']:35} ERROR")
            continue
        print(f"{r['sid']:5} {r['name']:35} {r.get('sharpe',0):>8.3f} "
              f"{r.get('annual_return',0):>9.2%} {r.get('max_drawdown',0):>9.2%} "
              f"{r.get('benchmark_sharpe',0):>8.3f}")

    print(f"\n=== END ===")
    print(f"All artifacts in: {report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
