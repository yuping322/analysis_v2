from __future__ import annotations

import argparse
import json

from analysis_v2.core.config import TEMP_BACKTEST_DIR


def register(subparsers: argparse._SubParsersAction) -> None:
    pt = subparsers.add_parser("trace", help="回测决策追踪：分析调仓日选股决策")
    pt.add_argument(
        "--run-id",
        required=True,
        help="回测 run_id（对应 data_cache/temp/backtest/<run_id>/）",
    )
    pt.add_argument("--date", help="只看某一日（YYYY-MM-DD）")
    pt.add_argument("--list-dates", action="store_true", help="仅列出所有调仓日")
    pt.add_argument("--json", action="store_true", help="输出 JSON")
    pt.set_defaults(handler=_cmd_trace)


def _cmd_trace(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting.trace import BacktestTrace

    path = TEMP_BACKTEST_DIR / args.run_id / "trace.jsonl"
    if not path.exists():
        print(f"Error: no trace found at {path}")
        return 1

    records = BacktestTrace.load(path)
    if not records:
        print(f"Error: empty trace at {path}")
        return 1

    if args.list_dates:
        seen: list[str] = []
        for r in records:
            d = r["date"]
            if d not in seen:
                seen.append(d)
        for d in seen:
            print(d)
        return 0

    if args.json:
        filtered = [r for r in records if not args.date or r["date"] == args.date]
        print(json.dumps(filtered, ensure_ascii=False, indent=2))
        return 0

    report = BacktestTrace.format_report(records, args.run_id, target_date=args.date)
    print(report)
    return 0
