#!/usr/bin/env python3
"""
Strategy A — 实盘跟踪监控脚本 (v2, 轻量版)

每天运行:
  1. 直接加载数据, 计算 S2_GrowthFlow composite score
  2. 输出 Top N 持仓, 保存到文件
  3. 与上一期持仓对比, 输出调入/调出名单
  4. 检查 stop-loss 触发

用法:
  uv run python scripts/strategy_a/tracker.py
  uv run python scripts/strategy_a/tracker.py --dry-run
  uv run python scripts/strategy_a/tracker.py --date 2026-06-30
  uv run python scripts/strategy_a/tracker.py --save output/tracker
"""
from __future__ import annotations

import argparse, csv, json, sys, time
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))


def build_S2_score(c, a_amt, v, pe, start, end, concurrent_rets):
    """Build S2 composite: yoy_eps_q(proxy) 50% + flow_net_mom_20(proxy) 50%.
    No look-ahead: uses concurrent_rets (c.pct_change())."""
    def safe_rank(fp):
        return fp.rank(axis=1, pct=True).clip(0.01, 0.99)
    pe_inv = 1.0 / pe.replace(0, np.nan)
    yoy = (pe_inv - pe_inv.shift(63)) / pe_inv.shift(63).replace(0, np.nan)
    yoy = yoy.replace([np.inf, -np.inf], np.nan)
    f_yoy = safe_rank(yoy)
    flow = (concurrent_rets * v).rolling(20, min_periods=10).sum()
    flow_amt = a_amt.rolling(20, min_periods=10).mean().replace(0, np.nan)
    f_flow = safe_rank(flow / flow_amt)
    comp = 0.5 * f_yoy + 0.5 * f_flow
    return comp.loc[start:end]


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A 实盘跟踪监控 (轻量版)")
    parser.add_argument("--dry-run", action="store_true", help="仅显示, 不落盘")
    parser.add_argument("--save", type=str, default="output/strategy_a_tracker",
                       help="输出目录 (默认 output/strategy_a_tracker)")
    parser.add_argument("--no-sync", action="store_true", help="跳过数据同步 (默认跳过)")
    parser.add_argument("--date", type=str, default=None, help="指定交易日 (默认最新)")
    parser.add_argument("--top-k", type=int, default=30, help="持仓数量 (默认30)")
    parser.add_argument("--stop-loss", type=float, default=0.07,
                       help="单票止损线 (默认-7%)")
    parser.add_argument("--prev-file", type=str, default=None,
                       help="上一期持仓 CSV (默认从 save 目录自动找)")
    args = parser.parse_args()

    out_dir = Path(args.save)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Get date
    date_str = args.date
    if date_str is None:
        sd_dir = project_root / "data_cache/market_data/daily/stock_daily"
        dates = sorted([d.name.split("=")[1] for d in sd_dir.glob("date=20*") if d.is_dir()])
        if dates:
            date_str = dates[-1]
        else:
            print("[Tracker] ERROR: No market data found")
            return 1

    print(f"\n[Tracker] === Strategy A Tracker — {date_str} ===\n")

    # Load data
    t0 = time.time()
    from analysis_v2.evaluation.fast_batch_evaluator import load_raw_data
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(
        "data_cache", "2025-09-01", date_str
    )
    print(f"  [Data] {c.shape}, {time.time()-t0:.1f}s")

    # Build composite
    t0 = time.time()
    start_warmup = "2025-10-01"  # 1 month warmup for rolling windows
    comp = build_S2_score(c, a_amt, v, pe, start_warmup, date_str, concurrent_rets)
    print(f"  [Factors] {time.time()-t0:.1f}s")

    # Latest scores
    if date_str not in comp.index:
        valid = [d for d in comp.index if str(d.date()) <= date_str]
        if not valid:
            print(f"  [Tracker] No data available for {date_str}")
            return 1
        pick_date = valid[-1]
    else:
        pick_date = pd.Timestamp(date_str)

    scores = comp.loc[pick_date].dropna().sort_values(ascending=False)
    picks = scores.head(args.top_k)
    out_path = out_dir / f"picks_{pick_date.date()}.csv"

    if args.dry_run:
        print(f"\n[Tracker] DRY RUN — Top {args.top_k} picks on {pick_date.date()}:")
        for i, (sym, sc) in enumerate(picks.items(), 1):
            print(f"  {i:2d}. {sym:<10s} score={sc:.4f}")
        return 0

    # Save picks
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "symbol", "score"])
        for i, (sym, sc) in enumerate(picks.items(), 1):
            w.writerow([i, sym, round(sc, 4)])
    print(f"  [Saved] {out_path}")

    # Print picks to console
    print(f"\n  Top {args.top_k} picks on {pick_date.date()}:")
    for i, (sym, sc) in enumerate(picks.items(), 1):
        print(f"    {i:2d}. {sym:<10s} score={sc:.4f}")

    # Compare with previous holdings
    prev_file = args.prev_file
    if prev_file is None:
        prev_candidates = sorted(out_dir.glob("picks_*.csv"))
        if len(prev_candidates) >= 2:
            prev_file = str(prev_candidates[-2])
            prev_df = pd.read_csv(prev_file)
            prev_picks = set(prev_df["symbol"].tolist())
            curr_picks = set(picks.index)
            new_entries = curr_picks - prev_picks
            removed = prev_picks - curr_picks
            print(f"\n  [Holdings Change vs {Path(prev_file).name}]")
            if new_entries:
                print(f"    🟢 New entries ({len(new_entries)}): {', '.join(sorted(new_entries)[:10])}")
                if len(new_entries) > 10: print(f"      ... and {len(new_entries)-10} more")
            if removed:
                print(f"    🔴 Removed ({len(removed)}): {', '.join(sorted(removed)[:10])}")
                if len(removed) > 10: print(f"      ... and {len(removed)-10} more")
        elif len(prev_candidates) == 1:
            print(f"\n  [Holdings] First run — no previous picks to compare.")
        else:
            print(f"\n  [Holdings] No previous picks found.")

    # Stop-loss check
    try:
        prev_candidates = sorted(out_dir.glob("picks_*.csv"))
        entry_date = None
        if len(prev_candidates) >= 2:
            prev_fn = prev_candidates[-2].stem
            entry_date_str = prev_fn.replace("picks_", "")
            try: entry_date = pd.Timestamp(entry_date_str)
            except: pass
        if entry_date is not None and entry_date in c.index:
            entry_prices = c.loc[entry_date]
            curr_prices = c.iloc[-1]
            triggered = []
            for sym, _ in picks.items():
                if sym not in curr_prices.index or sym not in entry_prices.index: continue
                entry = entry_prices[sym]
                curr = curr_prices[sym]
                if pd.notna(entry) and pd.notna(curr) and entry > 0:
                    loss = curr / entry - 1
                    if loss < -args.stop_loss:
                        triggered.append((sym, loss))
            if triggered:
                print(f"\n  🔴 STOP-LOSS TRIGGERED ({len(triggered)} stocks):")
                for sym, loss in sorted(triggered, key=lambda x: x[1]):
                    print(f"    {sym:<10s} loss={loss*100:.1f}%")
            else:
                print(f"\n  ✅ No stop-loss triggered")
        else:
            print(f"\n  ⚠️ Skip stop-loss: need >=2 pick files for entry reference")
    except Exception as e:
        print(f"\n  ⚠️ Stop-loss check failed: {e}")

    # Save latest prices for reference
    prices_path = out_dir / f"prices_{pick_date.date()}.csv"
    try:
        close_slice = c.loc[pick_date]
        with open(prices_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["symbol", "close"])
            for sym in picks.index:
                if sym in close_slice.index and pd.notna(close_slice[sym]):
                    w.writerow([sym, round(float(close_slice[sym]), 3)])
        print(f"  [Prices] Saved to {prices_path}")
    except Exception as e:
        print(f"  ⚠️ Prices save failed: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
