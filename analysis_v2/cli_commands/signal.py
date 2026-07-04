"""Signal detection subcommands — extracted from timing.py."""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from analysis_v2.core import cli_output
from analysis_v2.core.cli_utils import _print_table
def _normalize_date(s: str | None) -> str | None:
    """Normalize date string from YYYYMMDD to YYYY-MM-DD."""
    if s is None:
        return None
    s = s.strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s



logger = logging.getLogger(__name__)


def _cmd_list(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    names = SignalRegistry.list_all()
    if args.category:
        names = [
            n
            for n in names
            if getattr(SignalRegistry.get(n), "signal_type", "") == args.category
        ]

    if args.json:
        import json

        out = []
        for name in names:
            cls = SignalRegistry.get(name)
            out.append(
                {
                    "name": name,
                    "type": getattr(cls, "signal_type", ""),
                    "description": getattr(cls, "description", ""),
                    "timeframe": getattr(cls, "timeframe", "daily"),
                }
            )
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        if not names:
            print("No signals found")
            return 0
        rows = []
        for name in names:
            cls = SignalRegistry.get(name)
            rows.append(
                {
                    "name": name,
                    "type": getattr(cls, "signal_type", ""),
                    "timeframe": getattr(cls, "timeframe", "daily"),
                    "description": getattr(cls, "description", ""),
                }
            )
        cli_output.header(f"Available signals ({len(rows)})")
        _print_table(pd.DataFrame(rows))
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    try:
        signal_cls = SignalRegistry.get(args.name)
    except KeyError as e:
        logger.error("Signal not found: %s", e)
        return 1

    if hasattr(args, "timeout") and args.timeout:
        from analysis_v2.data.router import set_default_timeout

        set_default_timeout(float(args.timeout))

    import time

    start = time.time()
    try:
        signal = signal_cls(data_source=None)
        result = signal.detect(symbol=args.symbol, end_date=_normalize_date(args.end))
        elapsed = time.time() - start
        logger.info("Signal detect took %.1fs", elapsed)
    except Exception as e:
        logger.error(
            "Signal detection failed for %s on %s: %s", args.name, args.symbol, e
        )
        print(f"Error detecting {args.name} on {args.symbol}: {e}")
        return 1

    if not isinstance(result, pd.DataFrame) or result.empty:
        print(f"No signals detected for {args.name} on {args.symbol}")
        return 0
    if args.json:
        print(result.to_json(orient="records", indent=2, date_format="iso"))
    else:
        _print_table(result)
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalDetector, SignalRegistry

    symbols = (
        [s.strip() for s in args.symbols.split(",")]
        if args.symbols
        else [args.symbol]
        if args.symbol
        else []
    )

    if not symbols:
        print("Error: --symbol or --symbols required")
        return 1

    if hasattr(args, "timeout") and args.timeout:
        from analysis_v2.data.router import set_default_timeout

        set_default_timeout(float(args.timeout))

    if args.category:
        try:
            names = SignalRegistry.list_by_type(args.category)
        except Exception as e:
            logger.error("Cannot list signals by category '%s': %s", args.category, e)
            print(f"Error: {e}")
            return 1
    elif args.name:
        names = [args.name]
    else:
        names = SignalRegistry.list_all()

    if not names:
        print("No signals selected for scan")
        return 1

    print(f"Scanning {len(symbols)} symbol(s) with {len(names)} signal(s)...")
    end_date = _normalize_date(args.end)


    import time

    start = time.time()
    try:
        detector = SignalDetector.from_registry(names, data_source=None)
        elapsed_init = time.time() - start
        logger.info("SignalDetector init took %.1fs", elapsed_init)
    except Exception as e:
        logger.error("Failed to initialize SignalDetector: %s", e)
        print(f"Error: {e}")
        return 1

    if args.json:
        import json

        all_results = {}
        total_symbols = len(symbols)
        for i, sym in enumerate(symbols):
            try:
                sym_start = time.time()
                result = detector.detect_all(sym, end_date)
                sym_elapsed = time.time() - sym_start
                print(
                    f"  [{i + 1}/{total_symbols}] {sym} scanned in {sym_elapsed:.1f}s",
                    file=sys.stderr,
                )
                all_results[sym] = (
                    result.to_dict(orient="records") if not result.empty else []
                )
            except Exception as e:
                logger.warning("Scan failed for %s: %s", sym, e)
                all_results[sym] = {"error": str(e)}
        print(json.dumps(all_results, indent=2, ensure_ascii=False))
    else:
        total_symbols = len(symbols)
        for i, sym in enumerate(symbols):
            print(f"\n[{i + 1}/{total_symbols}] Scanning signals for {sym} ...")
            try:
                sym_start = time.time()
                result = detector.detect_all(sym, end_date)
                sym_elapsed = time.time() - sym_start
                if result.empty:
                    print(f"  No signals detected ({sym_elapsed:.1f}s)")
                else:
                    _print_table(result)
                    print(f"  ({sym_elapsed:.1f}s)")
            except Exception as e:
                print(f"  Scan failed for {sym}: {e}")
    print(f"\nScan complete: {time.time() - start:.1f}s total")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("signal", help="信号检测：列出/检测/扫描信号")
    p.add_argument("--json", action="store_true")
    sub = p.add_subparsers(dest="action", required=True)

    pl = sub.add_parser("list", help="列出所有信号")
    pl.add_argument("--category", type=str, help="按信号类型筛选")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(handler=_cmd_list)

    pd_ = sub.add_parser("detect", help="检测单个信号")
    pd_.add_argument("--name", type=str, required=True, help="信号名称")
    pd_.add_argument("--symbol", type=str, required=True, help="股票代码")
    pd_.add_argument("--end", type=str, help="截止日期")
    pd_.add_argument("--json", action="store_true")
    pd_.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    pd_.set_defaults(handler=_cmd_detect)

    ps = sub.add_parser("scan", help="扫描标的上的所有信号")
    ps.add_argument("--symbol", type=str, help="股票代码")
    ps.add_argument("--symbols", type=str, help="股票代码列表，逗号分隔")
    ps.add_argument("--name", type=str, help="信号名称")
    ps.add_argument("--category", type=str, help="信号类别")
    ps.add_argument("--end", type=str, help="截止日期")
    ps.add_argument("--json", action="store_true")
    ps.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    ps.set_defaults(handler=_cmd_scan)
