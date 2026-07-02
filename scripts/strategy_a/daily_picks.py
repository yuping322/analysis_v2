#!/usr/bin/env python3
"""
Strategy A — 每日质量多因子选股脚本

每日运行时输出 Top 30 选股，支持 --date 指定历史日期。

用法:
  uv run python scripts/strategy_a_daily_picks.py --date 2026-06-30
  uv run python scripts/strategy_a_daily_picks.py --top-k 10 --json  
  uv run python scripts/strategy_a_daily_picks.py --output output/daily_picks

该命令内部复用 analysis-v2 research strategy-a CLI 管道。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add project root
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strategy A 每日选股 — 质量多因子组合 Top 30",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/strategy_a_daily_picks.py                        # 最新交易日 Top 30
  python scripts/strategy_a_daily_picks.py --date 2026-06-30      # 指定日期
  python scripts/strategy_a_daily_picks.py --top-k 10 --json      # 输出 JSON
  python scripts/strategy_a_daily_picks.py --output output/picks   # 保存到文件
        """,
    )
    parser.add_argument("--date", type=str, default=None, help="选股日期 (默认最新交易日)")
    parser.add_argument("--top-k", type=int, default=30, help="选股数量 (默认30)")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("--output", type=str, default=None, help="输出 CSV 保存路径")
    args = parser.parse_args()

    # Get latest trading date if not specified
    date_str = args.date
    if date_str is None:
        # Default to latest in cache
        from pathlib import Path as _P
        sd_dir = _P("data_cache/market_data/daily/stock_daily")
        dates = sorted([d.name.split("=")[1] for d in sd_dir.glob("date=20*")])
        if not dates:
            print("ERROR: No data in cache", file=sys.stderr)
            return 1
        date_str = dates[-1]
        print(f"[StrategyA] Latest cached data: {date_str}")

    # Reuse the CLI handler via direct call
    # Build args namespace similar to CLI
    from argparse import Namespace
    ns = Namespace(
        action="picks",
        date=date_str,
        start="2026-01-01",
        end=date_str,
        top_k=args.top_k,
        rebalance="weekly",
        direction="long",
        json=args.json,
    )

    from analysis_v2.cli_commands.research import _cmd_strategy_a
    ret = _cmd_strategy_a(ns)
    
    # Save to CSV if requested — re-invoke with JSON to get structured output
    if args.output and ret == 0:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ns_json = Namespace(
            action="picks", date=date_str, start="2026-01-01", end=date_str,
            top_k=args.top_k, rebalance="weekly", direction="long", json=True,
        )
        import io, json
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        _cmd_strategy_a(ns_json)
        stdout_str = sys.stdout.getvalue()
        sys.stdout = old_stdout
        try:
            data = json.loads(stdout_str.strip())
            import csv
            with open(out_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["rank", "symbol", "score"])
                for pick in data.get("picks", []):
                    w.writerow([pick["rank"], pick["symbol"], pick["score"]])
            print(f"[DailyPicks] Saved to {out_path}")
        except Exception:
            # Fallback: save raw output
            with open(out_path.with_suffix(".txt"), "w") as f:
                f.write(stdout_str)
    
    return ret


if __name__ == "__main__":
    sys.exit(main())
