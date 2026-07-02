#!/usr/bin/env python3
"""
Strategy A — 每日选股脚本 (轻量版)

用法:
  python scripts/strategy_a/daily_picks.py                        # 最新交易日
  python scripts/strategy_a/daily_picks.py --date 2026-06-30      # 指定日期
  python scripts/strategy_a/daily_picks.py --top-k 10 --json      # JSON 输出
  python scripts/strategy_a/daily_picks.py --output picks.csv     # 保存到文件
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A 每日选股 — S2_GrowthFlow")
    parser.add_argument("--date", type=str, default=None, help="选股日期 (默认最新)")
    parser.add_argument("--top-k", type=int, default=30, help="选股数量")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("--output", type=str, default=None, help="CSV 保存路径")
    args = parser.parse_args()

    # Latest date
    sd_dir = project_root / "data_cache/market_data/daily/stock_daily"
    dates = sorted([d.name.split("=")[1] for d in sd_dir.glob("date=20*") if d.is_dir()])
    if not dates:
        print("ERROR: No market data found", file=sys.stderr)
        return 1
    date_str = args.date or dates[-1]

    # Load data
    from analysis_v2.evaluation.fast_batch_evaluator import load_raw_data
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data("data_cache", "2025-09-01", date_str)

    # Build S2 composite (no look-ahead)
    def safe_rank(fp):
        return fp.rank(axis=1, pct=True).clip(0.01, 0.99)

    pe_inv = 1.0 / pe.replace(0, np.nan)
    yoy = (pe_inv - pe_inv.shift(63)) / pe_inv.shift(63).replace(0, np.nan)
    yoy = yoy.replace([np.inf, -np.inf], np.nan)
    f_yoy = safe_rank(yoy)
    flow = (concurrent_rets * v).rolling(20, min_periods=10).sum()
    flow_amt = a_amt.rolling(20, min_periods=10).mean().replace(0, np.nan)
    f_flow = safe_rank(flow / flow_amt)
    comp = (0.5 * f_yoy + 0.5 * f_flow).loc["2025-10-01":date_str]

    pick_date = pd.Timestamp(date_str)
    if pick_date not in comp.index:
        valid = [d for d in comp.index if d <= pick_date]
        if not valid:
            print(f"ERROR: No data for {date_str}", file=sys.stderr)
            return 1
        pick_date = valid[-1]

    scores = comp.loc[pick_date].dropna().sort_values(ascending=False)
    picks = scores.head(args.top_k)

    # Output
    result = [{"rank": i+1, "symbol": sym, "score": round(float(sc), 4)} for i, (sym, sc) in enumerate(picks.items())]

    if args.json:
        print(json.dumps({"date": str(pick_date.date()), "top_k": args.top_k, "picks": result}))
    else:
        print(f"\n=== Strategy A Picks — {pick_date.date()} ===\n")
        print(f"{'Rank':<6} {'Symbol':<12} {'Score':<8}")
        print("-" * 26)
        for p in result:
            print(f"{p['rank']:<6} {p['symbol']:<12} {p['score']:.4f}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "symbol", "score"])
            for p in result:
                w.writerow([p["rank"], p["symbol"], p["score"]])
        print(f"Saved to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
