"""Signal domain — signal listing, detection, scanning."""

import argparse
import logging
from typing import Optional

import pandas as pd

from ._utils import _print_table

logger = logging.getLogger(__name__)


def _cmd_list(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    signal_registry = SignalRegistry
    names = signal_registry.list_all()

    if args.category:
        names = [n for n in names if getattr(signal_registry.get(n), "signal_type", "") == args.category]

    if args.json:
        import json
        out = []
        for name in names:
            cls = signal_registry.get(name)
            out.append({
                "name": name,
                "type": getattr(cls, "signal_type", ""),
                "description": getattr(cls, "description", ""),
                "timeframe": getattr(cls, "timeframe", "daily"),
            })
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        if not names:
            print("No signals found")
            return 0
        rows = []
        for name in names:
            cls = signal_registry.get(name)
            rows.append({
                "name": name,
                "type": getattr(cls, "signal_type", ""),
                "timeframe": getattr(cls, "timeframe", "daily"),
                "description": getattr(cls, "description", ""),
            })
        df = pd.DataFrame(rows)
        print(f"\nAvailable signals ({len(df)}):")
        _print_table(df)
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    try:
        signal_cls = SignalRegistry.get(args.name)
    except KeyError as e:
        logger.error("Signal not found: %s", e)
        return 1

    signal = signal_cls(data_source=None)
    result = signal.detect(symbol=args.symbol, end_date=args.end)

    if result.empty:
        print(f"No signals detected for {args.name} on {args.symbol}")
        return 0

    if args.json:
        import json
        print(result.to_json(orient="records", indent=2, date_format="iso"))
    else:
        _print_table(result)
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry, SignalDetector

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else [args.symbol]

    if args.category:
        names = SignalRegistry.list_by_type(args.category)
    elif args.name:
        names = [args.name]
    else:
        names = SignalRegistry.list_all()

    if not names:
        print("No signals selected for scan")
        return 1

    detector = SignalDetector.from_registry(names, data_source=None)

    if args.json:
        import json
        all_results = {}
        for sym in symbols:
            result = detector.detect_all(sym, args.end)
            all_results[sym] = result.to_dict(orient="records") if not result.empty else []
        print(json.dumps(all_results, indent=2, ensure_ascii=False))
    else:
        for sym in symbols:
            print(f"\n=== Scanning signals for {sym} ===")
            result = detector.detect_all(sym, args.end)
            if result.empty:
                print("No signals detected")
            else:
                _print_table(result)
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("signal", help="信号相关：列出/检测/扫描信号")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")

    sub = p.add_subparsers(dest="action", required=True)

    pl = sub.add_parser("list", help="列出所有信号")
    pl.add_argument("--category", type=str, help="按信号类型筛选")
    pl.set_defaults(handler=_cmd_list)

    pd_cmd = sub.add_parser("detect", help="检测单个信号")
    pd_cmd.add_argument("--name", type=str, required=True, help="信号名称")
    pd_cmd.add_argument("--symbol", type=str, required=True, help="股票代码")
    pd_cmd.add_argument("--end", type=str, help="截止日期")
    pd_cmd.set_defaults(handler=_cmd_detect)

    ps = sub.add_parser("scan", help="扫描标的上的所有信号")
    ps.add_argument("--symbol", type=str, help="股票代码")
    ps.add_argument("--symbols", type=str, help="股票代码列表，逗号分隔")
    ps.add_argument("--name", type=str, help="信号名称")
    ps.add_argument("--category", type=str, help="信号类别")
    ps.add_argument("--end", type=str, help="截止日期")
    ps.set_defaults(handler=_cmd_scan)
