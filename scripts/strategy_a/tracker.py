#!/usr/bin/env python3
"""
Strategy A — 实盘跟踪监控脚本

每天运行:
  1. 拉取最新数据 (复用 data sync 管道)
  2. 计算 composite score, 输出 Top 30 持仓
  3. 与上一期持仓对比, 输出调入/调出名单
  4. 检查 stop-loss 触发

用法:
  uv run python scripts/strategy_a_tracker.py                    # 全流程运行
  uv run python scripts/strategy_a_tracker.py --dry-run           # 只显示, 不执行
  uv run python scripts/strategy_a_tracker.py --save output/tracker
  uv run python scripts/strategy_a_tracker.py --no-sync           # 跳过数据同步
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A 实盘跟踪监控")
    parser.add_argument("--dry-run", action="store_true", help="仅显示, 不执行")
    parser.add_argument("--save", type=str, default="output/strategy_a_tracker",
                       help="输出目录 (默认 output/strategy_a_tracker)")
    parser.add_argument("--no-sync", action="store_true", help="跳过数据同步")
    parser.add_argument("--date", type=str, default=None, help="指定交易日")
    parser.add_argument("--top-k", type=int, default=30, help="持仓数量 (默认30)")
    parser.add_argument("--stop-loss", type=float, default=0.07,
                       help="单票止损线 (默认-7%)")
    parser.add_argument("--prev-file", type=str, default=None,
                       help="上一期持仓 CSV (默认从 save 目录找)")
    args = parser.parse_args()

    out_dir = Path(args.save)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Data sync (optional)
    if not args.no_sync and not args.dry_run:
        print("[Tracker] Syncing latest data...")
        import subprocess
        subprocess.run(["analysis-v2", "data", "sync", "daily"], capture_output=False)
        print("[Tracker] Sync done.")

    # Step 2: Get latest picks using the CLI handler
    from analysis_v2.cli_commands.research import _cmd_strategy_a
    from argparse import Namespace

    # Get latest date if not specified
    date_str = args.date
    if date_str is None:
        from pathlib import Path as _P
        sd_dir = _P("data_cache/market_data/daily/stock_daily")
        dates = sorted([d.name.split("=")[1] for d in sd_dir.glob("date=20*")])
        if dates:
            date_str = dates[-1]
        else:
            print("[Tracker] ERROR: No market data found")
            return 1

    print(f"\n[Tracker] === Strategy A Tracker — {date_str} ===\n")

    # Step 3: Run strategy-a picks
    ns = Namespace(
        action="picks", date=date_str, start="2026-01-01", end=date_str,
        top_k=args.top_k, rebalance="weekly", direction="long", json=False,
    )
    _cmd_strategy_a(ns)

    # Step 4: Save current picks for comparison
    picks_csv = out_dir / f"picks_{date_str}.csv"
    if not args.dry_run:
        ns_json = Namespace(
            action="picks", date=date_str, start="2026-01-01", end=date_str,
            top_k=args.top_k, rebalance="weekly", direction="long", json=True,
        )
        import io, json, csv
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        _cmd_strategy_a(ns_json)
        stdout_str = sys.stdout.getvalue()
        sys.stdout = old_stdout
        try:
            data = json.loads(stdout_str.strip())
            with open(picks_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["rank", "symbol", "score"])
                for pick in data.get("picks", []):
                    w.writerow([pick["rank"], pick["symbol"], pick["score"]])
            print(f"\n[Tracker] Current picks saved: {picks_csv}")
        except Exception as e:
            print(f"\n[Tracker] WARNING: failed to save picks: {e}")
            picks_csv = None
    else:
        picks_csv = None
        print(f"\n[Tracker] DRY RUN — picks not saved.")

    # Step 5: Compare with previous holdings
    prev_file = args.prev_file
    if prev_file is None:
        prev_candidates = sorted(out_dir.glob("picks_*.csv"))
        if len(prev_candidates) >= 2:
            prev_file = str(prev_candidates[-2])
        elif len(prev_candidates) == 1:
            print(f"\n[Tracker] Only one pick file found (no previous to compare).")
    if prev_file and Path(prev_file).exists():
        prev_df = pd.read_csv(prev_file)
        prev_picks = set(prev_df["symbol"].tolist())
        print(f"\n[Tracker] Previous holdings: {Path(prev_file).name}")
        print(f"  Previous top {args.top_k}: {len(prev_picks)} stocks")
    else:
        prev_picks = set()
        print(f"\n[Tracker] No previous picks file found; skipping comparison.")

    # Step 6: Stop-loss check
    if not args.dry_run and picks_csv and picks_csv.exists():
        # Load latest close data to check stop-loss
        try:
            from analysis_v2.evaluation.fast_batch_evaluator import load_raw_data
            _c, *_ = load_raw_data("data_cache", "2026-01-01", date_str)
            curr_picks = pd.read_csv(picks_csv)
            syms = curr_picks["symbol"].tolist()
            close_slice = _c.loc[date_str] if date_str in _c.index else _c.iloc[-1]
            entry_prices = _c.iloc[-20:].iloc[0]  # ~1 month ago entry
            for _, row in curr_picks.iterrows():
                sym = row["symbol"]
                if sym not in close_slice.index or sym not in entry_prices.index:
                    continue
                curr = close_slice[sym]
                entry = entry_prices[sym]
                if pd.isna(curr) or pd.isna(entry) or entry == 0:
                    continue
                loss = (curr / entry - 1)
                if loss < -args.stop_loss:
                    print(f"  🔴 STOP-LOSS: {sym} loss={loss*100:.1f}% (threshold {args.stop_loss*100:.0f}%)")
        except Exception as e:
            print(f"  ⚠️ Stop-loss check failed: {e}")
    else:
        print(f"  ⚠️ Skip stop-loss check (dry-run or no picks file).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
